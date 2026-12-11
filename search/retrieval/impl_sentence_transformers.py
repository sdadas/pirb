import logging
from typing import Dict

import torch
from sentence_transformers import SentenceTransformer

from .base import RetrieverBase, get_torch_dtype


class SentenceTransformerEmbeddings(RetrieverBase):

    def __init__(self, config: Dict):
        dtype = get_torch_dtype(config)
        model_kwargs = {"torch_dtype": dtype, **config.get("model_kwargs", {})}
        self.model = SentenceTransformer(
            model_name_or_path=config["name"],
            trust_remote_code=model_kwargs.get("trust_remote_code", True),
            model_kwargs=model_kwargs,
            config_kwargs=config.get("config_kwargs", {}),
            truncate_dim=config.get("truncate_dim"),
            revision=config.get("revision"),
        )
        if dtype == torch.float16:
            self.model.half()
        elif dtype == torch.bfloat16:
            self.model.bfloat16()
        if "max_seq_length" in config:
            self.model.max_seq_length = int(config["max_seq_length"])
        if config.get("padding_side") is not None:
            self.model.tokenizer.padding_side = config["padding_side"]
        self.model.eval()
        self._check_encode_kwargs(config.get("encode_kwargs", {}))

    def _check_encode_kwargs(self, encode_kwargs: Dict):
        if not encode_kwargs:
            return
        module_kwargs = list(self.model.module_kwargs["0"] or ())
        for key in encode_kwargs:
            if key not in module_kwargs:
                logging.info(f"'{key}' not in default encode kwargs")
                module_kwargs.append(key)
        self.model.module_kwargs["0"] = module_kwargs

    def encode(self, batch: str | list[str], convert_to_tensor: bool = False, **kwargs):
        return self.model.encode(batch, convert_to_tensor=convert_to_tensor, **kwargs)
