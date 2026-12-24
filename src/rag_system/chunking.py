"""Split text into passages that are exact slices of the original.

Keeping `text[start:end]` exact is what lets a citation point at a real place in the
document, so nothing here rewrites, trims or joins the text itself.
"""

import re
from collections.abc import Iterator
from typing import NamedTuple


class Span(NamedTuple):
    start: int
    end: int


def split_text(text: str, max_chars: int = 800, overlap_chars: int = 150) -> list[Span]:
    """Pack whole paragraphs into spans of up to `max_chars`.

    Paragraphs that are too long are split by line, then by sentence. Up to
    `overlap_chars` of whole trailing units are repeated at the start of the next span.
    """
    units = list(_units(text, max_chars))
    spans: list[Span] = []
    first = 0
    while first < len(units):
        last = first
        while last + 1 < len(units) and units[last + 1].end - units[first].start <= max_chars:
            last += 1
        spans.append(Span(units[first].start, units[last].end))
        if last + 1 == len(units):
            break
        following = last + 1
        while (
            following - 1 > first
            and units[last].end - units[following - 1].start <= overlap_chars
            and units[last + 1].end - units[following - 1].start <= max_chars
        ):
            following -= 1
        first = following
    return spans


def _units(text: str, max_chars: int) -> Iterator[Span]:
    for block in _split(text, Span(0, len(text)), r"\n[ \t]*\n\s*"):
        if block.end - block.start <= max_chars:
            yield block
            continue
        for line in _split(text, block, r"\n"):
            yield from _cut(text, line, max_chars)


def _split(text: str, span: Span, separator: str) -> Iterator[Span]:
    start = span.start
    for match in re.compile(separator).finditer(text, span.start, span.end):
        yield from _trim(text, start, match.start())
        start = match.end()
    yield from _trim(text, start, span.end)


def _cut(text: str, span: Span, max_chars: int) -> Iterator[Span]:
    start, end = span
    while end - start > max_chars:
        window = text[start : start + max_chars]
        sentence = max(window.rfind(mark) for mark in (". ", "? ", "! ")) + 1
        # Prefer a sentence end, then a space. Cut mid-word only if there is neither.
        cut = sentence if sentence > max_chars // 3 else window.rfind(" ")
        cut = cut if cut > 0 else max_chars
        yield from _trim(text, start, start + cut)
        start += cut
    yield from _trim(text, start, end)


def _trim(text: str, start: int, end: int) -> Iterator[Span]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        yield Span(start, end)
