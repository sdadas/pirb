import json
import math
import os
import re
from pathlib import Path
from threading import Lock

from data import IndexResult


class RerankerScoreLog:
    """Persist completed benchmark rankings by task and query ID."""

    def __init__(self, name: str):
        safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).rstrip(". ")
        if not safe_name:
            raise ValueError("Invalid configuration name for score log")
        self.path = Path("_logs") / f"{safe_name}.jsonl"
        self._rankings: dict[tuple[str, str], list[IndexResult]] = {}
        self._lock = Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as stream:
            stream.seek(0)
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                # An interrupted append may leave an incomplete final record.
                if not line.endswith(b"\n"):
                    stream.truncate(offset)
                    break
                try:
                    row = json.loads(line)
                    task_id, query_id = row["task_id"], row["id"]
                    docs, scores = row["docs"], row["scores"]
                    if (not isinstance(task_id, str) or not isinstance(query_id, str)
                            or not isinstance(docs, list) or not isinstance(scores, list)
                            or len(docs) != len(scores)
                            or not all(isinstance(doc, str) for doc in docs) or len(set(docs)) != len(docs)
                            or not all(type(score) in (int, float) and math.isfinite(score) for score in scores)):
                        raise ValueError("Invalid score record")
                    self._rankings[task_id, query_id] = [IndexResult(doc, score) for doc, score in zip(docs, scores)]
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    raise ValueError(f"Invalid score log {self.path} at byte {offset}") from exc

    def load(self, task_id: str, query_id: str) -> list[IndexResult] | None:
        with self._lock:
            return self._rankings.get((task_id, query_id))

    def store(self, task_id: str, query_id: str, results: list[IndexResult]):
        row = {"task_id": task_id, "id": query_id,
               "docs": [result.id for result in results], "scores": [result.score for result in results]}
        line = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            self._rankings[task_id, query_id] = results
