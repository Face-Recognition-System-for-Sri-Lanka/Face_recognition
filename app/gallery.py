"""In-memory 1:N gallery for standalone testing/benchmarking.

In the full system the gallery lives in PostgreSQL + pgvector (queried by the Spring Boot
backend). This class mirrors that behaviour (cosine similarity, top-k) so the service can
be evaluated on its own.
"""
from __future__ import annotations

import threading

import numpy as np


class Gallery:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._mat = np.zeros((0, 512), dtype=np.float32)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, person_id: str, emb: np.ndarray) -> None:
        with self._lock:
            self._ids.append(person_id)
            self._mat = np.vstack([self._mat, emb[None, :]])

    def clear(self) -> None:
        with self._lock:
            self._ids, self._mat = [], np.zeros((0, 512), dtype=np.float32)

    def search(self, emb: np.ndarray, k: int) -> list[tuple[str, float]]:
        with self._lock:
            if not self._ids:
                return []
            sims = self._mat @ emb          # both L2-normalised -> cosine
            idx = np.argsort(-sims)[:k]
            return [(self._ids[i], float(sims[i])) for i in idx]
