"""Read pages by what they look like, with Docling. It's for the pages that pypdf can't read.

This part is optional: `uv sync --extra scans` installs Docling, and `rag setup-scans` downloads
the 100 MB of models it needs. Nothing is downloaded while the app runs.
"""

import hashlib
import io
import math
import os
import re
import sys
import threading
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from rag_system.errors import Busy, NotConfigured
from rag_system.isolated import answer, read_apart

if TYPE_CHECKING:
    from PIL.Image import Image

# One fixed release of the models, and the SHA-256 of each file that gets used.
RELEASE = "https://github.com/docling-project/docling.rs/releases/download/models-v1-4bf6ab59c6bf"
MODELS = {
    "layout_heron_int8.onnx": "387be1f67bd58ec7fc575c53966492890d91af0810866bb383af45a18cc66161",
    "ocr_det.onnx": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    "ocr_rec_v6.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    "ocr_rec_v6_dict.txt": "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d",
}
SECONDS = 300.0
MEMORY_BYTES = 6 * 1024**3
THREADS = 4  # leaves the rest of a big server free to answer questions
MAX_WAITING = 5  # Each upload that waits holds one of the 40 threads that answer requests.
DOTS_PER_INCH = 200
MAX_PIXELS = 10_000_000  # An A4 page has 4 million.
# How sure Docling has to be of a page, from 0 to 1. On pages made worse step by step, it still
# got 92% of the words right at 0.97, but only 62% at 0.92.
MIN_SCORE = 0.95


class ScanReader:
    """Reads the given pages of a PDF, and leaves out the ones it can't read well."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._turn = threading.Lock()
        self._places = threading.BoundedSemaphore(MAX_WAITING)

    def __call__(self, data: bytes, pages: list[int]) -> dict[int, str]:
        if not self._places.acquire(blocking=False):
            raise Busy("The server is still reading other scans. Try again in a few minutes.")
        try:
            numbers = ",".join(map(str, pages))
            with self._turn:  # Each one takes over 1 GB of memory, so they go one at a time.
                found = read_apart(__name__, data, str(self._folder), numbers, seconds=SECONDS)
        finally:
            self._places.release()
        return {int(number): text for number, text in found.items()}


def scan_reader(folder: Path) -> ScanReader | None:
    """The reader, or None if it isn't set up."""
    ready = find_spec("docling_rs") and all(_file(folder, name).is_file() for name in MODELS)
    return ScanReader(folder) if ready else None


def set_up(folder: Path) -> None:
    """Download the models. Files that are already there and right are kept."""
    if not find_spec("docling_rs"):
        raise NotConfigured("Docling isn't installed. Run `uv sync --extra scans` first.")
    import httpx

    for name, expected in MODELS.items():
        file = _file(folder, name)
        if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == expected:
            continue
        print(f"Downloading {name}")
        reply = httpx.get(f"{RELEASE}/{name}", follow_redirects=True, timeout=300)
        if hashlib.sha256(reply.content).hexdigest() != expected:
            raise NotConfigured(f"{name} didn't download correctly. Try again.")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(reply.content)


def read_pages(data: bytes, pages: list[int], folder: Path) -> dict[int, str]:
    """What the separate process does."""
    os.environ["DOCLING_RS_PDF_THREADS"] = str(min(THREADS, os.cpu_count() or 1))
    from docling_rs import ConversionError, DocumentConverter
    from pypdfium2 import PdfDocument

    converter = DocumentConverter(artifacts_path=str(folder))
    pdf = PdfDocument(data)
    found = {}
    for number in pages:
        page = pdf[number - 1]
        scale = min(DOTS_PER_INCH / 72, math.sqrt(MAX_PIXELS / math.prod(page.get_size())))
        picture = io.BytesIO()
        straighten(page.render(scale=scale, grayscale=True).to_pil()).save(picture, "PNG")
        try:
            result = converter.convert_bytes("page.png", picture.getvalue())
        except ConversionError:
            continue
        text = tidy(result.document.export_to_text())
        if text.strip() and (result.pages[0]["ocr_score"] or 0) >= MIN_SCORE:
            found[number] = text
    return found


def straighten(page: "Image") -> "Image":
    """Turn a page that was scanned at a slight angle, up to 5 degrees.

    Without this, a table's amounts can end up on the row above or below. When the lines of text
    are level, the ink falls into sharp rows, so this picks the angle with the sharpest ones.
    """
    from PIL.Image import Resampling

    small = page.convert("L")
    small.thumbnail((1000, 1000))
    blurred = small.resize((small.width // 25 + 1, small.height // 25 + 1), Resampling.BOX)
    around = np.asarray(blurred.resize(small.size, Resampling.BILINEAR), dtype=np.int16)
    down, across = np.nonzero(np.asarray(small, dtype=np.int16) < around - 25)
    if not len(down):
        return page

    def sharpness(degrees: float) -> int:
        rows = (down - across * math.tan(math.radians(degrees)) + 100).astype(np.int64)
        return int((np.bincount(rows) ** 2).sum())

    rough = max(np.arange(-5, 5.1, 0.5), key=sharpness)
    angle = max(np.arange(rough - 0.4, rough + 0.41, 0.1), key=sharpness)
    return page.rotate(float(angle), resample=Resampling.BICUBIC, fillcolor=255)


def tidy(text: str) -> str:
    """Take out what Docling adds to a page's words, mostly around tables."""
    text = re.sub(r"^\|[-|]+\|\n", "", text, flags=re.M)  # the line under the headings
    text = re.sub(r" {2,}", " ", text)  # padding
    text = re.sub(r"\|(?: \|)+", "|", text)  # empty cells
    text = re.sub(r"^\| (.*) \|$", r"\1", text, flags=re.M)  # the left and right edges
    # A label can come out twice: on its own, and with its value.
    return re.sub(r"^(.+:)\n\n(?=\1)", "", text, flags=re.M)


def _file(folder: Path, name: str) -> Path:
    return folder / "models" / name  # where Docling looks for it


def main(folder: str, numbers: str) -> int:
    pages = [int(number) for number in numbers.split(",")]
    return answer(lambda data: read_pages(data, pages, Path(folder)), MEMORY_BYTES)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
