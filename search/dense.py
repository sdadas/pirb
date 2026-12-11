import logging
import math
import os
from typing import List, Iterable, Dict, Optional
from tqdm import tqdm
from backend import IndexBackend
from data import IndexInput
from search.base import SearchIndex
from search.retrieval import Retriever
from search.retrieval.base import EncoderCache, RetrieverBase


class DenseIndex(SearchIndex):

    def __init__(self, data_dir: str, encoder: Dict, *, encoder_cache: EncoderCache[RetrieverBase] | None = None):
        self._st_bs = encoder.get("batch_size", 32)
        self.data_dir = data_dir
        self.index_name = encoder["name"].replace("/", "_").replace(".", "_")
        self.encode_kwargs = encoder.get("encode_kwargs", {})
        self.index_dir = os.path.join(self.data_dir, self.index_name)
        self.backend = self._create_backend(encoder)
        self.normalize = encoder.get("normalize", True)
        self.encoder_spec = encoder
        self.query_prefix: Optional[str] = encoder.get("q_prefix", None)
        self.passage_prefix: Optional[str] = encoder.get("p_prefix", None)
        self.query_prefix_name: Optional[str] = encoder.get("q_prefix_name", None)
        self.passage_prefix_name: Optional[str] = encoder.get("p_prefix_name", None)
        self._encoder_cache = encoder_cache
        self.encoder: Optional[RetrieverBase] = None

    def _create_backend(self, encoder_spec: Dict):
        backend = encoder_spec.get("backend", "raw")
        if isinstance(backend, str):
            return IndexBackend.from_config({"backend_type": backend, "index_dir": self.index_dir})
        elif isinstance(backend, dict):
            return IndexBackend.from_config({**backend, "index_dir": self.index_dir})
        raise AssertionError("'backend' arg accepts backend name or backend config as dict")

    def _load_encoder(self):
        if self.encoder is not None:
            return
        if self._encoder_cache is None:
            self.encoder = Retriever.from_config(self.encoder_spec)
        else:
            self.encoder = self._encoder_cache.get_or_load(
                self.encoder_spec, lambda: Retriever.from_config(self.encoder_spec)
            )

    def _encode_kwargs(self, query: bool) -> Dict:
        kwargs = {
            "normalize_embeddings": self.normalize,
            "batch_size": self._st_bs,
            "convert_to_tensor": self.backend.supports_tensors()
        }
        prefix = self.query_prefix if query else self.passage_prefix
        prefix_name = self.query_prefix_name if query else self.passage_prefix_name
        if prefix:
            kwargs["prompt"] = prefix
        elif prefix_name:
            kwargs["prompt_name"] = prefix_name
            if "jina-embeddings-v3" in self.index_name:
                kwargs["task"] = prefix_name
            elif "jina-embeddings-v4" in self.index_name or "jina-embeddings-v5" in self.index_name:
                if prefix_name in ("query", "passage", "document"):
                    kwargs["task"] = "retrieval"
                elif prefix_name == "text-matching":
                    kwargs["task"] = "text-matching"
                    kwargs["prompt_name"] = None
        kwargs.update(self.encode_kwargs)
        return kwargs

    def exists(self) -> bool:
        return self.backend.exists()

    def build(self, docs: Iterable[IndexInput]):
        self._load_encoder()
        ids, texts = [], []
        for doc in docs:
            ids.append(doc.id)
            texts.append(doc.text)
        logging.info("Building dense index %s", self.index_dir)
        os.makedirs(self.index_dir, exist_ok=True)
        embeddings = []
        mega_batch_size = 1_048_576  # split large datasets into parts to avoid cuda OOM
        parts_num = int(math.ceil(len(texts) / mega_batch_size))
        idx = 1
        for i in range(0, len(texts), mega_batch_size):
            if parts_num > 1:
                logging.info(f"Encoding data part {idx} of {parts_num}")
            batch = texts[i:i + mega_batch_size]
            batch_emb = self.encoder.encode(batch, **self._encode_kwargs(query=False))
            idx += 1
            if self.backend.supports_tensors():
                embeddings.append(batch_emb.detach().cpu())
            else:
                embeddings.append(batch_emb)
        self.backend.build(embeddings, ids)

    def search(self, queries: List[IndexInput], k: int, batch_size=1024, verbose=True, cache_prefix=None,
               overwrite=False) -> Dict:
        results = self.load_results_from_cache(k, cache_prefix) if not overwrite else None
        if results is not None: return results
        self._load_encoder()
        results = {}
        for i in tqdm(range(0, len(queries), batch_size), desc="Searching in dense index", disable=not verbose):
            batch = queries[i:i + batch_size]
            batch_results = self._search_vectors(batch, k)
            results.update(batch_results)
        self.save_results_to_cache(k, cache_prefix, results)
        return results

    def _search_vectors(self, batch: List[IndexInput], top_k: int) -> Dict:
        texts = [val.text for val in batch]
        qids = [val.id for val in batch]
        kwargs = self._encode_kwargs(query=True)
        kwargs["show_progress_bar"] = False
        emb = self.encoder.encode_queries(texts, **kwargs)
        return self.backend.search(emb, qids, top_k)

    def name(self):
        return f"dense_{self.index_name}"

    def __len__(self):
        return 0

    def model_dict(self) -> Dict:
        return self.encoder_spec

    def index_path(self) -> str:
        return self.index_dir

    def __del__(self):
        if hasattr(self, "backend") and self.backend is not None:
            self.backend.close()
