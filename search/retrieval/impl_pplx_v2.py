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
            model_name, config=self.model.config, revision=revision, padding_side="right"
        )

    def encode(self, batch: str | list[str], convert_to_tensor: bool = False, **kwargs):
        kwargs.setdefault("show_progress_bar", True)
        return self._encode(self.model.encode, batch, convert_to_tensor, **kwargs)

    def encode_queries(self, batch: str | list[str], convert_to_tensor: bool = False, **kwargs):
        return self._encode(self.model.encode_queries, batch, convert_to_tensor, **kwargs)

    @staticmethod
    def _encode(encode, batch: str | list[str], convert_to_tensor: bool, **kwargs):
        if isinstance(batch, str):
            batch = [batch]
        order = sorted(range(len(batch)), key=lambda index: len(batch[index]), reverse=True)
        rows = encode([[batch[index]] for index in order], convert_to_numpy=not convert_to_tensor, **kwargs)

        # Match each embedding to its original document or query ID before concatenating.
        ordered_rows = [None] * len(batch)
        for index, row in zip(order, rows, strict=True):
            ordered_rows[index] = row
        return torch.cat(ordered_rows) if convert_to_tensor else np.concatenate(ordered_rows)
