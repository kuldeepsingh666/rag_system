import pytest

from conftest import draft
from rag_system.models import Passage
from rag_system.verify import verify

# ruff: noqa: RUF001
TEXT = "Revenue was $45M in 2022.\nIt was “strong” – the best   year yet, with 1,245 customers."
PASSAGE = Passage(
    number=1,
    document_id="d",
    document="report.txt",
    title="Report",
    text=TEXT,
    start=100,
    end=190,
    score=1,
)


def check(text: str, number: int, quote: str) -> tuple[int, int]:
    kept, problems = verify(draft((text, number, quote)).statements, [PASSAGE])
    return len(kept), len(problems)


def test_real_quote_is_kept_with_its_place_in_the_document() -> None:
    kept, problems = verify(
        draft(("2022 revenue was $45M.", 1, "Revenue was $45M in 2022")).statements, [PASSAGE]
    )
    citation = kept[0].citations[0]
    assert problems == []
    assert (citation.start, citation.end) == (100, 124)
    assert citation.quote == "Revenue was $45M in 2022"


@pytest.mark.parametrize(
    "quote",
    [
        'It was "strong" - the best',  # plain punctuation for curly quotes and a long dash
        "the best year yet",  # one space for several
        "in 2022. It was",  # a space for a line break
        "REVENUE WAS $45M",
    ],
)
def test_harmless_differences_are_accepted(quote: str) -> None:
    assert check("It went well.", 1, quote) == (1, 0)


@pytest.mark.parametrize(
    ("text", "number", "quote"),
    [
        ("Revenue fell.", 1, "Revenue fell sharply"),  # not in the passage
        ("Revenue rose.", 2, "Revenue was $45M in 2022"),  # no such passage
        ("Revenue was $54M.", 1, "Revenue was $45M in 2022"),  # number changed
        ("Revenue rose 73%.", 1, "Revenue was $45M in 2022"),  # number worked out
        ("Yes.", 1, "in"),  # too short to prove anything
        ("Yes.", 1, ""),
    ],
)
def test_unsupported_statements_are_removed(text: str, number: int, quote: str) -> None:
    assert check(text, number, quote) == (0, 1)


def test_thousands_separators_do_not_matter() -> None:
    assert check("There were 1245 customers.", 1, "with 1,245 customers") == (1, 0)
