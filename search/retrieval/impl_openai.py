import logging
import os
import random
import traceback
from functools import partial
from multiprocessing import Pool
from typing import Any, Callable, Dict, List, Union

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizer

from .base import RetrieverBase


class OpenAIEmbeddings(RetrieverBase):

    def __init__(self, config: Dict):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.config = config
        self.model = config["name"]
        self.api_name = config.get("api_name", self.model)
        self.api_base = config["api_base"]
        self.api_key = config.get("api_key", "-")
        if self.api_key and self.api_key.startswith("$"):
            self.api_key = os.environ[self.api_key[1:]]
        self.batch_size = config.get("batch_size", 32)
        self.tokenizer: Any = self._create_tokenizer(self.model)
        self.truncate_func = self._truncate_prompt_noop
        if self.tokenizer is not None:
            self.truncate_func: Callable = (
                self._truncate_prompt_tokens_hf
                if isinstance(self.tokenizer, PreTrainedTokenizer)
                else self._truncate_prompt_tokens_tiktoken
            )
        self.max_len = config.get("model_max_length")
        self.threads = config.get("threads", 8)
        logging.info("Using remote embeddings via OpenAI API")

    def _create_tokenizer(self, model_name: str):
        if model_name.startswith("openai/"):
            import tiktoken
            model_name = model_name.removeprefix("openai/")
            return tiktoken.encoding_for_model(model_name)
        elif model_name.startswith("gemini/"):
            return None
        else:
            return AutoTokenizer.from_pretrained(model_name)

    def encode(self, batch: Union[str, List[str]], convert_to_tensor: bool = False, **kwargs):
        if isinstance(batch, str):
            batch = [batch]
        if kwargs.get("prompt", None) is not None:
            prompt = kwargs["prompt"]
            batch = [prompt + val for val in batch]
        results = []
        pbar = tqdm(total=len(batch), disable=not kwargs.get("show_progress_bar", True))
        with Pool(processes=self.threads) as executor:
            generator = list(self._get_chunks(batch))
            partial_func = partial(
                OpenAIEmbeddings._encode_batch, api_name=self.api_name, api_base=self.api_base, api_key=self.api_key
            )
            for thread_result in executor.imap(partial_func, generator):
                if convert_to_tensor:
                    embeddings = torch.tensor(thread_result, dtype=torch.float32)
                else:
                    embeddings = np.array(thread_result, dtype=np.float32)
                results.append(embeddings)
                pbar.update(self.batch_size)
        pbar.close()
        return torch.vstack(results) if convert_to_tensor else np.vstack(results)

    def _get_chunks(self, data: List[str]):
        for i in range(0, len(data), self.batch_size):
            batch = data[i:i + self.batch_size]
            batch = [(val if len(val.strip()) > 0 else "?") for val in batch]
            yield self.truncate_func(batch, self.max_len)

    def _truncate_prompt_tokens_hf(self, batch, max_len):
        truncated = []
        for i in range(0, len(batch)):
            tokens = self.tokenizer.encode(batch[i], add_special_tokens=True, truncation=True, max_length=max_len)
            text = self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            truncated.append(text)
        return truncated

    def _truncate_prompt_tokens_tiktoken(self, batch, max_len):
        truncated = []
        for i in range(0, len(batch)):
            tokens = self.tokenizer.encode(batch[i])
            tokens = tokens[:max_len]
            text = self.tokenizer.decode(tokens)
            truncated.append(text)
        return truncated

    def _truncate_prompt_noop(self, batch, max_len):
        return batch

    @staticmethod
    def _encode_batch(batch: List[str], api_name: str, api_base: Union[List, str], api_key: str):
        from openai import OpenAI
        if isinstance(api_base, list):
            api_base = random.choice(api_base)
        client = OpenAI(api_key=api_key, base_url=api_base)
        try:
            result = client.embeddings.create(
                input=batch, model=api_name, encoding_format="float", timeout=300
            )
            embeddings = [val.embedding for val in result.data]
        except Exception as e:
            traceback.print_exc()
            raise e
        client.close()
        return embeddings
