"""Read the text of a PDF with pypdf, and find the pages where that doesn't work.

Some pages are pictures, such as scans. Others look fine on screen but hold the wrong letters,
because the font doesn't say which letter each shape is. "Press" then comes out as "3UHVV".
Both kinds have to be read from what the page looks like.
"""

import io
import re
import sys
import unicodedata
from typing import Any

from rag_system.errors import UnreadableDocument
from rag_system.isolated import answer

MEMORY_BYTES = 1024**3
FEW_CHARACTERS = 100  # Scanning apps often add a line of real text, such as their name.
SCAN_PIXELS = 400_000  # An A4 page scanned at 72 dots per inch has 500,000. Logos have fewer.
DRAWING_BYTES = 5_000  # Letters turned into shapes take more than this. Lines and boxes don't.


def extract(data: bytes) -> tuple[list[str], list[int]]:
    """The text of every page, and the numbers of the pages that have to be looked at."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    texts: list[str] = []
    unread: list[int] = []
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableDocument("The PDF is password protected.")
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if is_garbled(text):
                text = ""
                unread.append(number)
            elif len(text.strip()) < FEW_CHARACTERS and _is_picture(page):
                unread.append(number)
            texts.append(text)
    except (PyPdfError, ValueError, KeyError, TypeError, OSError, RecursionError) as error:
        raise UnreadableDocument("The PDF is damaged or can't be read.") from error
    return texts, unread


def is_garbled(text: str) -> bool:
    """Whether text can't be what the page shows.

    The signs are characters that nobody prints, and words with hardly any vowels.
    """
    kinds = [unicodedata.category(c) for c in text if not c.isspace()]
    unprintable = kinds.count("Cc") + kinds.count("Cn") + text.count("\N{REPLACEMENT CHARACTER}")
    # Bullets and icons are often private characters, so a page can have a fair number of those.
    if unprintable > 0.03 * len(kinds) or kinds.count("Co") > 0.3 * len(kinds):
        return True
    letters = "".join(re.findall(r"\b[A-Za-z]{3,20}\b", text)).lower()
    return len(letters) > 200 and sum(map(letters.count, "aeiouy")) < 0.2 * len(letters)


def _is_picture(page: Any) -> bool:
    """Whether a page shows more than its text: a scan, or letters turned into shapes."""
    if _pixels(page.get("/Resources")) >= SCAN_PIXELS:
        return True
    contents = page.get_contents()
    return contents is not None and len(contents.get_data()) > DRAWING_BYTES


def _pixels(resources: Any, depth: int = 3) -> int:
    """The size of a page's pictures, including the ones inside its forms."""
    total = 0
    objects = (resources.get_object() or {}).get("/XObject") if resources is not None else None
    for entry in (objects.get_object() if objects is not None else {}).values():
        item = entry.get_object()
        if item.get("/Subtype") == "/Image":
            total += int(item.get("/Width", 0)) * int(item.get("/Height", 0))
        elif depth:
            total += _pixels(item.get("/Resources"), depth - 1)
    return total


if __name__ == "__main__":
    sys.exit(answer(extract, MEMORY_BYTES))
