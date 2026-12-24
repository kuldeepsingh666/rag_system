import random
from itertools import pairwise

import pytest

from rag_system.chunking import split_text


def test_short_text_is_one_span() -> None:
    assert split_text("  Hello there.  ") == [(2, 14)]


@pytest.mark.parametrize("text", ["", "   \n\n  "])
def test_blank_text_has_no_spans(text: str) -> None:
    assert split_text(text) == []


def test_paragraphs_stay_whole_when_they_fit() -> None:
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."
    spans = split_text(text, max_chars=50, overlap_chars=0)
    assert [text[a:b] for a, b in spans] == [
        "First paragraph here.\n\nSecond paragraph here.",
        "Third paragraph here.",
    ]


def test_overlap_repeats_whole_paragraphs() -> None:
    text = "\n\n".join(f"Paragraph number {n}." for n in range(6))
    spans = split_text(text, max_chars=66, overlap_chars=25)
    for (_, end), (start, _) in pairwise(spans):
        assert start < end
        assert text[start:].startswith("Paragraph")


@pytest.mark.parametrize("seed", range(30))
def test_any_text_is_covered_in_order_within_the_limit(seed: int) -> None:
    rng = random.Random(seed)
    pieces = ["word", "longerword", ". ", " ", "\n", "\n\n", "é😀", "x" * rng.randint(1, 400)]
    text = "".join(rng.choice(pieces) for _ in range(400))
    limit = rng.randint(20, 300)
    spans = split_text(text, max_chars=limit, overlap_chars=rng.randint(0, limit - 1))

    covered: set[int] = set()
    for start, end in spans:
        assert 0 < end - start <= limit
        covered.update(range(start, end))
    assert all(i in covered for i, c in enumerate(text) if not c.isspace())
    assert [s.start for s in spans] == sorted({s.start for s in spans})
