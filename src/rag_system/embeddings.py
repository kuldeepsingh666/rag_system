"""Turn text into vectors, so search can match meaning as well as words."""

import math
from array import array
from collections.abc import Sequence
from typing import Protocol

from rag_system.errors import ModelUnavailable
from rag_system.http import JsonClient

Vector = array[float]


class Embedder(Protocol):
    id: str

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Return one unit-length vector per text."""


class RemoteEmbedder:
    """Any server with OpenAI's embeddings API: OpenAI, Gemini, Ollama, vLLM and more."""

    batch_size = 100

    def __init__(self, id: str, label: str, client: JsonClient) -> None:
        self.id = id
        self._label = label
        self._model = id.partition("/")[2]
        self._client = client

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            reply = self._client.post("/embeddings", {"model": self._model, "input": batch})
            rows = sorted(reply.get("data") or [], key=lambda row: row.get("index", 0))
            if len(rows) != len(batch):
                raise ModelUnavailable(f"{self._label} didn't return a vector for every text.")
            vectors += [unit(row["embedding"]) for row in rows]
        return vectors


def unit(values: Sequence[float]) -> Vector:
    length = math.sqrt(math.sumprod(values, values)) or 1.0
    return array("f", (value / length for value in values))
