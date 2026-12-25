"""Reading scans with Docling. The last tests need it to be set up, and are skipped otherwise."""

import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import ROOT
from rag_system import scans
from rag_system.errors import Busy, NotConfigured
from rag_system.loading import read_file
from rag_system.settings import Settings

SAMPLE = ROOT / "demo" / "scanned_invoice.pdf"
FOLDER = Settings().docling_models
needs_docling = pytest.mark.skipif(not scans.scan_reader(FOLDER), reason="Docling isn't set up")


def test_tables_and_labels_are_tidied() -> None:
    written = (
        "Payment due:\n\nPayment due: April 21\n\n"
        "| Item  |   Quantity |    | Total   |\n|-------|------------|----|---------|\n"
        "| Chair |         24 |    | $9,240  |\n| Sum   |            |    | $9,240  |"
    )
    tidied = "Payment due: April 21\n\nItem | Quantity | Total\nChair | 24 | $9,240\nSum | $9,240"
    assert scans.tidy(written) == tidied


@pytest.fixture
def one_model(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(scans, "find_spec", lambda _: True)
    monkeypatch.setattr(scans, "MODELS", {"a.onnx": hashlib.sha256(b"model").hexdigest()})
    return "a.onnx"


def test_setup_downloads_what_is_missing(
    one_model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asked = []

    def get(url: str, **_: object) -> SimpleNamespace:
        asked.append(url)
        return SimpleNamespace(content=b"model")

    monkeypatch.setattr("httpx.get", get)
    assert scans.scan_reader(tmp_path) is None
    scans.set_up(tmp_path)
    scans.set_up(tmp_path)
    assert asked == [f"{scans.RELEASE}/{one_model}"]
    assert scans.scan_reader(tmp_path) is not None


def test_setup_refuses_a_file_that_was_changed(
    one_model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("httpx.get", lambda *_, **__: SimpleNamespace(content=b"something else"))
    with pytest.raises(NotConfigured, match=one_model):
        scans.set_up(tmp_path)
    assert scans.scan_reader(tmp_path) is None


def test_setup_says_when_docling_is_not_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(scans, "find_spec", lambda _: None)
    with pytest.raises(NotConfigured, match="uv sync --extra scans"):
        scans.set_up(tmp_path)


def test_scans_are_read_one_at_a_time_and_only_a_few_can_wait(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    running, most, done = [], [], threading.Event()

    def read_apart(*_: object, **__: object) -> dict[str, str]:
        running.append(1)
        most.append(len(running))
        done.wait(10)
        running.pop()
        return {"1": "text"}

    monkeypatch.setattr(scans, "read_apart", read_apart)
    reader = scans.ScanReader(tmp_path)
    with ThreadPoolExecutor(scans.MAX_WAITING + 1) as pool:
        first = [pool.submit(reader, b"", [1]) for _ in range(scans.MAX_WAITING)]
        while reader._places._value:
            time.sleep(0.01)
        with pytest.raises(Busy):
            reader(b"", [1])
        done.set()
        assert [upload.result() for upload in first] == [{1: "text"}] * scans.MAX_WAITING
    assert max(most) == 1
    assert reader(b"", [1]) == {1: "text"}


@pytest.mark.skipif(not find_spec("PIL"), reason="Pillow isn't installed")
@pytest.mark.parametrize("degrees", [-4.3, 0, 1.7])
def test_tilted_pages_are_straightened(degrees: float) -> None:
    from PIL import Image, ImageDraw

    page = Image.new("L", (1200, 1600), 255)
    draw = ImageDraw.Draw(page)
    for line in range(150, 1450, 40):
        draw.rectangle((200, line, 1000, line + 12), fill=0)
    level = scans.straighten(page.rotate(degrees, fillcolor=255))
    left, right = level.crop((300, 0, 320, 1600)), level.crop((880, 0, 900, 1600))
    tops = [side.point(lambda value: 255 * (value < 128)).getbbox()[1] for side in (left, right)]
    assert abs(tops[0] - tops[1]) <= 3
    blank = Image.new("L", (1200, 1600), 255)
    assert scans.straighten(blank) is blank


@needs_docling
def test_a_real_scan_is_read_by_docling() -> None:
    contents = read_file(SAMPLE.name, SAMPLE.read_bytes(), scans.scan_reader(FOLDER))
    assert contents.scanned_pages == [1]
    assert "Payment due: April 21, 2024" in contents.text
    assert "Ergonomic task chair | 24 | $385.00 | $9,240.00" in contents.text
    assert "Total due | $46,166.75" in contents.text


@needs_docling
def test_pages_without_clear_text_are_left_out() -> None:
    import io

    from PIL import Image

    blank = io.BytesIO()
    Image.new("L", (1240, 1754), 250).save(blank, "PDF", resolution=150)
    assert scans.read_pages(blank.getvalue(), [1], FOLDER) == {}
    assert list(scans.read_pages(SAMPLE.read_bytes(), [1], FOLDER)) == [1]
