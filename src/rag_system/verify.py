"""Check a drafted answer against the passages it cites.

This is plain string matching, not another model call, so it gives the same result every
time. It proves that quotes are real and numbers aren't made up. It can't prove that a
quote really supports the sentence it is attached to.
"""

import re

from rag_system.models import Citation, DraftCitation, DraftStatement, Passage, Statement

# Curly quotes and long dashes, by code point, to their plain keyboard versions.
FOLD = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: "-"}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
MIN_QUOTE_CHARS = 4


def verify(
    statements: list[DraftStatement], passages: list[Passage]
) -> tuple[list[Statement], list[str]]:
    """Return the statements that hold up, and the reason each other one doesn't."""
    by_number = {passage.number: passage for passage in passages}
    kept: list[Statement] = []
    problems: list[str] = []
    for statement in statements:
        found = [_locate(citation, by_number) for citation in statement.citations]
        citations = [citation for citation in found if citation is not None]
        if not citations:
            problems.append(f"No exact quote backs this up: {statement.text!r}")
            continue
        cited = " ".join(by_number[citation.passage].text for citation in citations)
        invented = _numbers(statement.text) - _numbers(cited)
        if invented:
            listed = ", ".join(sorted(invented))
            problems.append(f"{listed} isn't in the cited passages: {statement.text!r}")
            continue
        kept.append(Statement(text=statement.text, citations=citations))
    return kept, problems


def _locate(citation: DraftCitation, passages: dict[int, Passage]) -> Citation | None:
    passage = passages.get(citation.passage)
    words = citation.quote.translate(FOLD).split()
    if passage is None or len("".join(words)) < MIN_QUOTE_CHARS:
        return None
    # Allow any run of whitespace between words. FOLD swaps single characters, so offsets
    # in the folded text are offsets in the original too.
    pattern = r"\s+".join(re.escape(word) for word in words)
    match = re.search(pattern, passage.text.translate(FOLD), re.IGNORECASE)
    if match is None:
        return None
    return Citation(
        passage=passage.number,
        document_id=passage.document_id,
        document=passage.document,
        quote=passage.text[match.start() : match.end()],
        start=passage.start + match.start(),
        end=passage.start + match.end(),
    )


def _numbers(text: str) -> set[str]:
    return {number.replace(",", "").rstrip(".") for number in NUMBER.findall(text)}
