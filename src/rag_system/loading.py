"""Turn an uploaded file into plain text."""

import io
import unicodedata
from pathlib import PurePosixPath

from rag_system.errors import UnreadableDocument, UnsupportedFileType

TEXT_TYPES = {".txt", ".md"}
SUPPORTED_TYPES = TEXT_TYPES | {".pdf"}


def clean_name(name: str) -> str:
    """Drop any folders and control characters from a file name sent by a client."""
    base = PurePosixPath(name.replace("\\", "/")).name
    base = "".join(c for c in base if unicodedata.category(c)[0] != "C").strip()
    return base[:200]


def read_text(name: str, data: bytes) -> str:
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        supported = ", ".join(sorted(SUPPORTED_TYPES))
        raise UnsupportedFileType(f"Can't read {suffix or 'this file type'}. Use {supported}.")
    text = _read_pdf(data) if suffix == ".pdf" else _decode(data)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if not text.strip():
        raise UnreadableDocument("The file has no readable text. Scanned PDFs need OCR first.")
    return text


def title_of(text: str) -> str:
    first = next(line.strip() for line in text.splitlines() if line.strip())
    return first.lstrip("# ")[:120]


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise UnreadableDocument("The file isn't valid UTF-8 text.") from error


def _read_pdf(data: bytes) -> str:
    # Imported here because most documents are text, and this makes starting faster.
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableDocument("The PDF is password protected.")
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except (PyPdfError, ValueError, KeyError, TypeError, OSError, RecursionError) as error:
        raise UnreadableDocument("The PDF is damaged or can't be read.") from error
