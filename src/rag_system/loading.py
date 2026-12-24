"""Turn an uploaded file into plain text."""

import os
import subprocess
import sys
import unicodedata
from pathlib import PurePosixPath

from rag_system.errors import UnreadableDocument, UnsupportedFileType

TEXT_TYPES = {".txt", ".md"}
SUPPORTED_TYPES = TEXT_TYPES | {".pdf"}
PDF_SECONDS = 60.0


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
    """Read a PDF in a process of its own, so a hostile one can't hang or exhaust the server."""
    if sys.platform == "emscripten":  # A browser tab can't start processes, and risks only itself.
        from rag_system.pdf import extract

        return extract(data)
    # The process gets none of this one's settings, because those include API keys.
    environment = {name: os.environ[name] for name in ("SYSTEMROOT",) if name in os.environ}
    try:
        done = subprocess.run(
            [sys.executable, "-m", "rag_system.pdf"],
            input=data,
            capture_output=True,
            env=environment,
            timeout=PDF_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        raise UnreadableDocument("The PDF takes too long to read. Try splitting it.") from error
    if done.returncode == 0:
        return done.stdout.decode()
    reason = done.stdout.decode() or "The PDF is damaged or can't be read."
    raise UnreadableDocument(reason)
