"""Answers without a language model."""

import re

from rag_system.models import Draft, DraftCitation, DraftStatement, Passage, Usage
from rag_system.search import KeywordIndex, tokenize


class QuotingModel:
    """Quotes the lines that share the most rare words with the question.

    It declines unless a passage has every name and number in the question, and more than
    half of its words. It can't rephrase, combine or reason, so its quotes can still miss the
    point. It exists so the app, the tests, the search evaluation and the browser demo run
    without a key.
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
        # A file name can say what the text doesn't, as in doc_05_sarah_chen_bio.txt.
        texts = [f"{passage.document.replace('_', ' ')}\n{passage.text}" for passage in passages]
        index = KeywordIndex(texts, words=_stems)
        wanted = set(_stems(question))
        names = _names(question)
        total = sum(index.rarity(word) for word in wanted if index.contains(word))
        scored: list[tuple[float, int, str]] = []
        for passage, text in zip(passages, texts, strict=True):
            around = set(_stems(text))
            found = wanted & around
            if not names <= around or len(found) * 2 <= len(wanted):
                continue
            for line in dict.fromkeys(passage.text.splitlines()):
                here = set(_stems(line))
                if not found & here or len(here) < 2:
                    continue
                # Words on the line count in full, words elsewhere in the passage count half.
                score = sum(index.rarity(word) * (1.0 if word in here else 0.5) for word in found)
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
    return set(_stems(" ".join(marked)))


def _stems(text: str) -> list[str]:
    """Words cut to five letters, so that "founded" also finds "founder"."""
    return [word[:5] if word.isalpha() else word for word in tokenize(text)]
