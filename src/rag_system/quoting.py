"""Answers without a language model."""

import re
from collections.abc import Iterator
from typing import NamedTuple

from rag_system.models import Draft, DraftCitation, DraftStatement, Passage, Usage
from rag_system.search import KeywordIndex, tokenize

QUESTION_WORDS = {"much", "many", "long", "often"}  # as in "how much"


class Block(NamedTuple):
    """A paragraph, or a few lines of a long one."""

    passage: Passage
    text: str
    headings: str  # the file's name and title, and the line above


class QuotingModel:
    """Quotes the paragraphs that share the most rare words with the question.

    It declines unless one paragraph has every name and number in the question, and more than half
    of its words. Its headings count too. It can't rephrase, combine or reason, so its quotes can
    still miss the point. It exists so the app, the tests, the search evaluation and the browser
    demo run without a key.
    """

    id = "offline/quoting"
    label = "Quotes only, no AI"
    # Reading costs nothing here, so it can look at more passages than a paid model.
    max_passages: int | None = 20
    max_quotes = 4
    block_chars = 350

    def plan(self, question: str) -> tuple[list[str], Usage]:
        parts = [part.strip(" ,?.") for part in re.split(r"[?;]|,? and ", question)]
        useful = [part for part in parts if len(tokenize(part)) >= 2]
        return (useful[:3] if len(useful) > 1 else []), Usage()

    def draft(
        self, question: str, passages: list[Passage], feedback: str = ""
    ) -> tuple[Draft, Usage]:
        blocks = list(self._blocks(passages))
        index = KeywordIndex([block.text for block in blocks], words=_stems)
        wanted = set(_stems(question)) - QUESTION_WORDS
        # Words with a capital or a digit, leaving out the one that starts the question.
        marked = [word for word in question.split()[1:] if word != word.lower() or _has_digit(word)]
        names = set(_stems(" ".join(marked)))
        codes = set(_stems(" ".join(filter(_has_digit, marked))))  # such as INV-20877 or 2023
        scored: list[tuple[float, Block]] = []
        for position, score in index.scores(wanted).items():
            block = blocks[position]
            here = set(_stems(block.text))
            around = set(_stems(block.headings)) | codes & set(_stems(block.passage.text))
            found = wanted & (here | around)
            # Text with nothing but the question's own words can't answer it.
            if names <= found and len(found) * 2 > len(wanted) and not here <= wanted:
                scored.append((score + index.weigh(found - here) / 2, block))
        scored.sort(key=lambda item: -item[0])
        statements = [
            DraftStatement(
                text=block.text,
                citations=[DraftCitation(passage=block.passage.number, quote=block.text)],
            )
            for score, block in scored[: self.max_quotes]
            if score >= 0.4 * scored[0][0]
        ]
        return Draft(answerable=bool(statements), statements=statements), Usage()

    def _blocks(self, passages: list[Passage]) -> Iterator[Block]:
        seen = set()
        for passage in passages:
            # A file name can say what the text doesn't, as in doc_05_sarah_chen_bio.txt.
            about = f"{passage.document.replace('_', ' ')}\n{passage.title}"
            above = ""
            for start, text in self._split(passage.text):
                place = (passage.document_id, passage.start + start)  # Passages can overlap.
                is_heading = "\n" not in text and text.endswith(":")
                if place not in seen and not is_heading and len(set(_stems(text))) > 1:
                    seen.add(place)
                    yield Block(passage, text, f"{about}\n{above}")
                above = text.rpartition("\n")[2]

    def _split(self, text: str) -> Iterator[tuple[int, str]]:
        """Paragraphs and where they start. Long ones, as in most PDFs, are cut between lines."""
        for paragraph in re.finditer(r"\S.*(?:\n.*\S.*)*", text):
            start = end = paragraph.start()
            for line in re.finditer(r".+", paragraph[0]):
                line_end = paragraph.start() + line.end()
                if line_end - start > self.block_chars and end > start:
                    yield start, text[start:end]
                    start = paragraph.start() + line.start()
                end = line_end
            yield start, text[start:end]


def _has_digit(word: str) -> bool:
    return any(c.isdigit() for c in word)


def _stems(text: str) -> list[str]:
    """Words cut to five letters, so that "founded" also finds "founder"."""
    return [word[:5] if word.isalpha() else word for word in tokenize(text)]
