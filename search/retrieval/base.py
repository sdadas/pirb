from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Dict
import torch


class RetrieverBase(ABC):

    @abstractmethod
    def encode(self, batch: str | list[str], convert_to_tensor: bool = False, **kwargs):
        raise NotImplementedError()

    def encode_queries(self, batch: str | list[str], **kwargs):
        return self.encode(batch, **kwargs)


class EncoderCache[Encoder]:
    """Keep the most recently loaded encoder for one benchmark configuration."""
    INDEX_OPTIONS = {
        "backend", "tasks", "normalize", "q_prefix", "p_prefix", "q_prefix_name", "p_prefix_name",
    }

    def __init__(self):
        self._entry: tuple[dict[str, Any], Encoder] | None = None

    def get_or_load(self, config: dict[str, Any], load: Callable[[], Encoder]) -> Encoder:
        key = {name: value for name, value in config.items() if name not in self.INDEX_OPTIONS}
        if self._entry is not None and self._entry[0] == key:
            return self._entry[1]

        self._entry = None
        key = deepcopy(key)
        encoder = load()
        self._entry = (key, encoder)
        return encoder

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._entry = None


def get_torch_dtype(config: Dict) -> torch.dtype:
    if config.get("fp16", False):
        return torch.float16
    if config.get("bf16", False):
        return torch.bfloat16
    return torch.float32
