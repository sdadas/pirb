import os
from typing import Dict, List, Union

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from .base import RetrieverBase


class VLLMEmbeddings(RetrieverBase):

    def __init__(self, config: Dict):
        self.config = config
        self.batch_size = config.get("batch_size", 32)
        self.max_len = self.config["max_seq_length"] if "max_seq_length" in self.config else None
        self.model_name = self.config["name"]
        self.truncate_dim = config.get("truncate_dim", None)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = self._create_model()

    def _create_model(self):
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        from vllm import LLM
        dtype = "float32"
        if self.config.get("fp16", False):
            dtype = "float16"
        elif self.config.get("bf16", False):
            dtype = "bfloat16"
        extra_args = dict(self.config.get("model_kwargs", {}))
        if "max_seq_length" in self.config:
            extra_args["max_model_len"] = self.config["max_seq_length"]
        if self.truncate_dim is not None:
            extra_args["hf_overrides"] = {"matryoshka_dimensions": [self.truncate_dim]}
        args = {
            "model": self.model_name,
            "dtype": dtype,
            "runner": "pooling",
            "convert": "embed",
            **extra_args
        }
        return LLM(**args)

    def encode(self, batch: Union[str, List[str]], convert_to_tensor: bool = False, **kwargs):
        from vllm import PoolingParams
        normalize = kwargs.get("normalize_embeddings", False)
        if isinstance(batch, str):
            batch = [batch]
        if kwargs.get("prompt", None) is not None:
            prompt = kwargs["prompt"]
            batch = [prompt + val for val in batch]
        pbar = tqdm(total=len(batch), disable=not kwargs.get("show_progress_bar", True))
        results = []
        for i in range(0, len(batch), self.batch_size):
            mini_batch = batch[i:i + self.batch_size]
            if self.max_len is not None:
                mini_batch = self._truncate_prompt_tokens(mini_batch)
            params = PoolingParams(dimensions=self.truncate_dim, normalize=normalize)
            outputs = self.model.embed(mini_batch, pooling_params=params, use_tqdm=False)
            result = [val.outputs.embedding for val in outputs]
            if convert_to_tensor:
                embeddings = torch.tensor(result, dtype=torch.float32)
            else:
                embeddings = np.array(result, dtype=np.float32)
            results.append(embeddings)
            pbar.update(self.batch_size)
        pbar.close()
        return torch.vstack(results) if convert_to_tensor else np.vstack(results)

    def _truncate_prompt_tokens(self, batch):
        truncated = []
        for i in range(0, len(batch)):
            tokens = self.tokenizer.encode(batch[i], add_special_tokens=True, truncation=True, max_length=self.max_len)
            texts = self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            truncated.append(texts)
        return truncated
