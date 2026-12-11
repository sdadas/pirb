from functools import partial
from itertools import batched
from typing import Dict

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .base import RetrieverBase, get_torch_dtype


class PplxContextualEmbedding(RetrieverBase):

    def __init__(self, config: Dict):
        model_name = config["name"]
        revision = config.get("revision")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_kwargs = {"dtype": get_torch_dtype(config), **config.get("model_kwargs", {})}
        self.model = AutoModel.from_pretrained(model_name, revision=revision, **model_kwargs).to(device).eval()
        # The checkpoint's lazy tokenizer uses a private Transformers revision attribute.
        self.model.tokenizer = AutoTokenizer.from_pretrained(
            model_name, config=self.model.config, revision=revision, padding_side="right", truncation_side="right"
        )
        max_seq_length = config.get("max_seq_length")
        self.max_seq_length = int(max_seq_length) if max_seq_length is not None else None
        if self.max_seq_length is not None:
            prefix = self.model.tokenizer(self.model.config.document_prefix, split_special_tokens=True)
            prefix_length = len(prefix["input_ids"])
            if min(self.max_seq_length, self.model.config.document_length) < prefix_length:
                raise ValueError(f"The PPLX document length limit must be at least {prefix_length} tokens")

    def encode(self, batch: str | list[str], convert_to_tensor: bool = False, **kwargs):
        kwargs.setdefault("show_progress_bar", True)
        return self._encode(self.model.encode, batch, convert_to_tensor, query=False, **kwargs)

    def encode_queries(self, batch: str | list[str], convert_to_tensor: bool = False, **kwargs):
        return self._encode(self.model.encode_queries, batch, convert_to_tensor, query=True, **kwargs)

    def _encode(self, encode, batch: str | list[str], convert_to_tensor: bool, *, query: bool, **kwargs):
        if isinstance(batch, str):
            batch = [batch]
        if self.max_seq_length is not None:
            batch = self._truncate_inputs(batch, query)
        order = sorted(range(len(batch)), key=lambda index: len(batch[index]), reverse=True)
        rows = encode([[batch[index]] for index in order], convert_to_numpy=not convert_to_tensor, **kwargs)

        # Match each embedding to its original document or query ID before concatenating.
        ordered_rows = [None] * len(batch)
        for index, row in zip(order, rows, strict=True):
            ordered_rows[index] = row
        return torch.cat(ordered_rows) if convert_to_tensor else np.concatenate(ordered_rows)

    def _truncate_inputs(self, batch: list[str], query: bool) -> list[str]:
        config = self.model.config
        prefix = "" if query else config.document_prefix
        model_limit = config.query_length if query else config.document_length
        # The model prepends one query token after tokenization. Documents include their prefix here.
        limit = min(self.max_seq_length, model_limit) - int(query)
        tokenize = partial(
            self.model.tokenizer, truncation=True, max_length=limit + 1, return_offsets_mapping=True,
            split_special_tokens=True, return_token_type_ids=False,
        )
        truncated = []
        for texts in batched(batch, 1024):
            offsets_by_text = tokenize([prefix + text for text in texts])["offset_mapping"]
            for text, offsets in zip(texts, offsets_by_text, strict=True):
                while len(offsets) > limit:
                    # Several tokens can share a character. Drop it if the cut splits its tokens.
                    end = min(offsets[limit - 1][1], offsets[limit][0]) - len(prefix)
                    text = text[:max(0, min(end, len(text) - 1))]
                    offsets = tokenize(prefix + text)["offset_mapping"]
                truncated.append(text)
        return truncated
