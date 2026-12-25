"""Keyword search, vector search, and a fair way to combine the two."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from functools import cached_property
from typing import TYPE_CHECKING

from rag_system.embeddings import Vector
from rag_system.store import StoredChunk

if TYPE_CHECKING:
    from rag_system.vectors import VectorIndex

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lower-case words without stopwords, with simple plurals folded together."""
    words = re.findall(r"\w+", text.casefold())
    return [
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        for word in words
        if word not in STOPWORDS
    ]


class KeywordIndex:
    """BM25 over an inverted index."""

    def __init__(
        self,
        texts: Sequence[str],
        k1: float = 1.2,
        b: float = 0.75,
        words: Callable[[str], list[str]] = tokenize,
    ) -> None:
        self.size = len(texts)
        self._words = words
        lengths = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, text in enumerate(texts):
            counts = Counter(words(text))
            lengths.append(sum(counts.values()))
            for word, count in counts.items():
                self._postings[word].append((position, count))
        average = (sum(lengths) / self.size) if self.size else 0.0
        self._k1 = k1
        self._norms = [k1 * (1 - b + b * length / (average or 1)) for length in lengths]

    def weigh(self, words: Iterable[str]) -> float:
        """The inverse document frequency of some words together. Rare ones weigh the most."""
        total = 0.0
        for word in words:
            found = len(self._postings.get(word, ()))
            total += math.log(1 + (self.size - found + 0.5) / (found + 0.5))
        return total

    def scores(self, words: Iterable[str]) -> dict[int, float]:
        """The score of every text that has at least one of the words, by its position."""
        scores: dict[int, float] = defaultdict(float)
        for word in words:
            weight = self.weigh([word]) * (self._k1 + 1)
            for position, count in self._postings.get(word, ()):
                scores[position] += weight * count / (count + self._norms[position])
        return scores

    def search(self, query: str, k: int) -> list[int]:
        scores = self.scores(set(self._words(query)))
        return sorted(scores, key=lambda position: (-scores[position], position))[:k]


class SearchIndex:
    """An in-memory snapshot of the store. It never changes, so searches need no locks."""

    def __init__(self, revision: int, chunks: list[StoredChunk], vectors: list[bytes]) -> None:
        self.revision = revision
        self.chunks = chunks
        self._raw_vectors = vectors

    @cached_property
    def keywords(self) -> KeywordIndex:
        return KeywordIndex([f"{chunk.title}\n{chunk.text}" for chunk in self.chunks])

    @cached_property
    def vectors(self) -> "VectorIndex":
        # Imported here so that keyword search works where FAISS isn't installed.
        from rag_system.vectors import VectorIndex

        return VectorIndex(self._raw_vectors)

    def by_keyword(self, query: str, k: int) -> list[int]:
        return self.keywords.search(query, k)

    def by_vector(self, vector: Vector, k: int) -> list[int]:
        return self.vectors.search(vector, k) if self.chunks else []


def fuse(rankings: Iterable[Sequence[int]], constant: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion.

    BM25 and cosine scores are on different scales, so this combines positions in each
    list instead of scores. Results that several searches agree on rise to the top.
    """
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            scores[position] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
