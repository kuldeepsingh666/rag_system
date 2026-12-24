"""Vector search with FAISS. Only imported when there is an embedding model."""

from collections.abc import Sequence

import faiss
import numpy as np

from rag_system.embeddings import Vector


class VectorIndex:
    def __init__(self, vectors: Sequence[bytes]) -> None:
        rows = np.frombuffer(b"".join(vectors), dtype=np.float32).reshape(len(vectors), -1)
        self._size = len(rows)
        self._index = faiss.IndexFlatIP(rows.shape[1])
        self._index.add(rows)

    def search(self, vector: Vector, k: int) -> list[int]:
        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        _, found = self._index.search(query, min(k, self._size))
        return [int(position) for position in found[0] if position >= 0]
