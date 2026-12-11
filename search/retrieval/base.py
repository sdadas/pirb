from abc import ABC, abstractmethod
from typing import Dict
import torch


class RetrieverBase(ABC):

    @abstractmethod
    def encode(self, batch: str | list[str], convert_to_tensor: bool = False, **kwargs):
        raise NotImplementedError()

    def encode_queries(self, batch: str | list[str], **kwargs):
        return self.encode(batch, **kwargs)


def get_torch_dtype(config: Dict) -> torch.dtype:
    if config.get("fp16", False):
        return torch.float16
    if config.get("bf16", False):
        return torch.bfloat16
    return torch.float32
