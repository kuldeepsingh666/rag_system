"""Turn an uploaded file into plain text."""

import sys
import unicodedata
from collections.abc import Callable, Sequence
from pathlib import PurePosixPath
from typing import NamedTuple

from rag_system.errors import UnreadableDocument, UnsupportedFileType
from rag_system.isolated import read_apart

TEXT_TYPES = {".txt", ".md"}
SUPPORTED_TYPES = TEXT_TYPES | {".pdf"}
PDF_SECONDS = 60.0
NO_TEXT = "The file has no text."
NEEDS_DOCLING = (
    "This PDF has no usable text, as with a scan. This app can read it once Docling is set up. "
    'See "Scanned PDFs" in the README.'
)
CANT_BE_READ = "This PDF couldn't be read. It may be blurry, handwritten or in another script."

# Reads pages by what they look like. It gets a PDF and page numbers, and returns the text of
# the pages it can read. The server uses Docling. The browser demo passes its own.
ReadScans = Callable[[bytes, list[int]], dict[int, str]]


class Contents(NamedTuple):
    text: str
    scanned_pages: Sequence[int] = ()  # read by what they look like, so letters can be wrong
    unread_pages: Sequence[int] = ()


def clean_name(name: str) -> str:
    """Drop any folders and control characters from a file name sent by a client."""
    base = PurePosixPath(name.replace("\\", "/")).name
    base = "".join(c for c in base if unicodedata.category(c)[0] != "C").strip()
    return base[:200]


def read_file(name: str, data: bytes, read_scans: ReadScans | None = None) -> Contents:
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        supported = ", ".join(sorted(SUPPORTED_TYPES))
        raise UnsupportedFileType(f"Can't read {suffix or 'this file type'}. Use {supported}.")
    found = _read_pdf(data, read_scans) if suffix == ".pdf" else Contents(_decode(data))
    text = found.text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if not text.strip():
        scan = CANT_BE_READ if read_scans else NEEDS_DOCLING
        raise UnreadableDocument(scan if found.unread_pages else NO_TEXT)
    return found._replace(text=text)


def title_of(text: str) -> str:
    first = next(line.strip() for line in text.splitlines() if line.strip())
    return first.lstrip("# ")[:120]


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise UnreadableDocument("The file isn't valid UTF-8 text.") from error


def _read_pdf(data: bytes, read_scans: ReadScans | None) -> Contents:
    if sys.platform == "emscripten":  # A browser tab can't start processes, and risks only itself.
        from rag_system.pdf import extract

        pages, unread = extract(data)
    else:
        pages, unread = read_apart("rag_system.pdf", data, seconds=PDF_SECONDS)
    found: dict[int, str] = {}
    if unread and read_scans:
        try:
            found = read_scans(data, unread)
        except UnreadableDocument:
            if not any(page.strip() for page in pages):
                raise  # Otherwise, keep the pages that did have text.
        pages = [found.get(number, text) for number, text in enumerate(pages, 1)]
    # PDFs can hold characters that can't be saved.
    text = "\n\n".join(pages).encode("utf-8", "replace").decode()
    return Contents(text, sorted(found), [number for number in unread if number not in found])
