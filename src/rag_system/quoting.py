"""Answers without a language model."""

import re

from rag_system.models import Draft, DraftCitation, DraftStatement, Passage, Usage
from rag_system.search import KeywordIndex, tokenize


class QuotingModel:
    """Quotes the lines that share the most rare words with the question.

    It declines when a name or number in the question isn't in the passages. It can't
    rephrase, combine or reason. It exists so the app, the tests, the search evaluation and
    the browser demo run without a key.
    """

    id = "offline/quoting"
    label = "No AI model, quotes only"
    threshold = 0.5
    max_lines = 3

    def plan(self, question: str) -> tuple[list[str], Usage]:
        parts = [part.strip(" ,?.") for part in re.split(r"[?;]|,? and ", question)]
        useful = [part for part in parts if len(tokenize(part)) >= 2]
        return (useful[:3] if len(useful) > 1 else []), Usage()

    def draft(
        self, question: str, passages: list[Passage], feedback: str = ""
    ) -> tuple[Draft, Usage]:
        texts = [f"{passage.document}\n{passage.text}" for passage in passages]
        index = KeywordIndex(texts)
        wanted = {word for word in tokenize(question) if index.contains(word)}
        names = _names(question)
        total = sum(index.rarity(word) for word in wanted)
        scored: list[tuple[float, int, str]] = []
        for passage, text in zip(passages, texts, strict=True):
            around = set(tokenize(text))
            for line in dict.fromkeys(passage.text.splitlines()):
                here = set(tokenize(line))
                if not wanted & here or not names <= around or len(here) < 2:
                    continue
                # Words on the line count in full, words elsewhere in the passage count half.
                score = sum(
                    index.rarity(word) * (1.0 if word in here else 0.5) for word in wanted & around
                )
                scored.append((score / total, passage.number, line.strip()))
        best = [item for item in sorted(scored, key=lambda s: -s[0]) if item[0] >= self.threshold]
        statements = [
            DraftStatement(text=line, citations=[DraftCitation(passage=number, quote=line)])
            for _, number, line in best[: self.max_lines]
        ]
        return Draft(answerable=bool(statements), statements=statements), Usage()


def _names(question: str) -> set[str]:
    """Words with a capital or a digit, leaving out the one that starts the question."""
    words = question.split()[1:]
    marked = [word for word in words if any(c.isupper() or c.isdigit() for c in word)]
    return set(tokenize(" ".join(marked)))
