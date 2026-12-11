from typing import Dict

from .base import RetrieverBase


class Retriever:

    @staticmethod
    def from_config(config: Dict) -> RetrieverBase:
        retriever_type = config.get("type")
        if retriever_type == "vllm":
            from .impl_vllm import VLLMEmbeddings
            return VLLMEmbeddings(config)
        if retriever_type == "api":
            from .impl_openai import OpenAIEmbeddings
            return OpenAIEmbeddings(config)
        if retriever_type == "pplx_v2":
            from .impl_pplx_v2 import PplxContextualEmbedding
            return PplxContextualEmbedding(config)

        from .impl_sentence_transformers import SentenceTransformerEmbeddings
        return SentenceTransformerEmbeddings(config)
