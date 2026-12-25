import io
import json
import sys
import time
import zlib
from pathlib import Path

import pytest

from conftest import ROOT
from rag_system.errors import UnreadableDocument, UnsupportedFileType
from rag_system.isolated import answer
from rag_system.loading import clean_name, read_file, title_of
from rag_system.pdf import extract, is_garbled

SCAN = (ROOT / "demo" / "scanned_invoice.pdf").read_bytes()


def make_pdf(text: str, repeat: int = 1, pages: int = 1) -> bytes:
    """A small PDF. Every page draws the same text, `repeat` times."""
    drawn = f"({text}) Tj " * repeat
    stream = zlib.compress(f"BT /F1 24 Tf 72 700 Td {drawn}ET".encode())
    page = (
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 3 0 R"
        b"/Resources<</Font<</F1 4 0 R>>>>>>"
    )
    kids = b" ".join(b"%d 0 R" % number for number in range(5, 5 + pages))
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[%b]/Count %d>>" % (kids, pages),
        b"<</Length %d/Filter/FlateDecode>>stream\n%b\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        *[page] * pages,
    ]
    body, offsets = b"%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += b"%d 0 obj%b endobj\n" % (number, content)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return (
        body
        + b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
        + table
        + b"trailer<</Size %d/Root 1 0 R>>" % (len(objects) + 1)
        + b"\nstartxref\n%d\n%%%%EOF" % len(body)
    )


def test_reads_text_and_pdf() -> None:
    assert read_file("a.TXT", b"\xef\xbb\xbfone\r\ntwo") == ("one\ntwo", (), ())
    assert read_file("a.pdf", make_pdf("Hello PDF")) == ("Hello PDF", [], [])


@pytest.mark.parametrize(
    ("name", "data", "error"),
    [
        ("a.exe", b"MZ", UnsupportedFileType),
        ("noextension", b"text", UnsupportedFileType),
        ("a.txt", b"\xff\xfe\x00", UnreadableDocument),
        ("a.txt", b"  \n ", UnreadableDocument),
        ("a.pdf", b"not a pdf", UnreadableDocument),
        ("a.pdf", b"", UnreadableDocument),
    ],
)
def test_bad_files_are_refused(name: str, data: bytes, error: type[Exception]) -> None:
    with pytest.raises(error):
        read_file(name, data)


def test_names_lose_folders_and_control_characters() -> None:
    assert clean_name("../../etc/pass\x00wd.txt") == "passwd.txt"
    assert clean_name("C:\\files\\report.pdf") == "report.pdf"


def test_title_is_the_first_line_with_text() -> None:
    assert title_of("\n\n# Annual report\nMore") == "Annual report"


def test_a_pdf_made_to_take_hours_is_given_up_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rag_system.loading.PDF_SECONDS", 1.0)
    hostile = make_pdf("A", repeat=100_000, pages=3000)
    assert len(hostile) < 1024 * 1024
    started = time.monotonic()
    with pytest.raises(UnreadableDocument, match="too long"):
        read_file("a.pdf", hostile)
    assert time.monotonic() - started < 10


def test_reading_a_pdf_cannot_see_api_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = tmp_path / "environment"
    fake = tmp_path / "python"
    fake.write_text(f"""#!/bin/sh\n/usr/bin/env > {seen}\necho '{{"result": [["text"], []]}}'\n""")
    fake.chmod(0o755)
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setattr("rag_system.isolated.sys.executable", str(fake))
    assert read_file("a.pdf", b"").text == "text"
    assert "secret" not in seen.read_text()


def test_a_reader_that_crashes_is_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\nkill -9 $$\n")
    fake.chmod(0o755)
    monkeypatch.setattr("rag_system.isolated.sys.executable", str(fake))
    with pytest.raises(UnreadableDocument, match="damaged"):
        read_file("a.pdf", b"")
    assert caplog.records[-1].status == -9


@pytest.mark.parametrize(
    ("data", "reply"),
    [
        (make_pdf("Hello PDF"), {"result": [["Hello PDF"], []]}),
        (SCAN, {"result": [[""], [1]]}),
        (b"no", {"error": "The PDF is damaged or can't be read."}),
    ],
)
def test_the_reading_process(
    monkeypatch: pytest.MonkeyPatch, data: bytes, reply: dict[str, object]
) -> None:
    written = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
    monkeypatch.setattr(sys, "stdout", written)
    monkeypatch.setattr("resource.setrlimit", lambda *_: None)
    assert answer(extract, 1024) == 0
    assert json.loads(written.getvalue()) == reply


def with_scan(first: str, last: str) -> bytes:
    """A PDF with a scanned page between two pages of text."""
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for data in (make_pdf(first), SCAN, make_pdf(last)):
        writer.append(PdfReader(io.BytesIO(data)))
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_scanned_pages_are_read_and_put_back_in_place() -> None:
    asked = []

    def read_scans(_: bytes, pages: list[int]) -> dict[int, str]:
        asked.append(pages)
        return {2: "Total due $46,166.75"}

    contents = read_file("a.pdf", with_scan("Cover letter", "Kind regards"), read_scans)
    assert asked == [[2]]
    assert contents == ("Cover letter\n\nTotal due $46,166.75\n\nKind regards", [2], [])


def test_pages_that_cannot_be_read_are_listed() -> None:
    def fail(_: bytes, pages: list[int]) -> dict[int, str]:
        raise UnreadableDocument("The PDF takes too long to read.")

    for reader in (None, lambda _data, _pages: {}, fail):
        contents = read_file("a.pdf", with_scan("Cover letter", "Kind regards"), reader)
        assert contents == ("Cover letter\n\n\n\nKind regards", [], [2])


def test_a_file_that_is_all_scans_needs_a_reader() -> None:
    def fail(_: bytes, pages: list[int]) -> dict[int, str]:
        raise UnreadableDocument("The PDF takes too long to read.")

    with pytest.raises(UnreadableDocument, match="Docling"):
        read_file("a.pdf", SCAN)
    with pytest.raises(UnreadableDocument, match="blurry"):
        read_file("a.pdf", SCAN, lambda _data, _pages: {})
    with pytest.raises(UnreadableDocument, match="too long"):
        read_file("a.pdf", SCAN, fail)


@pytest.mark.parametrize(
    "text",
    [
        "3UHVV\x035HOHDVH\x03\x10\x037HFK9HQWXUH\x03$QQRXQFHV",  # Letters without a table of names.
        "\ue001\ue002\ue003 \ue004\ue005",
        "Pub\ufffd\ufffdca\ufffdons",
        "GRFXPHQWV WKDW ORRN ILQH RQ VFUHHQ EXW KDYH WKH ZURQJ OHWWHUV " * 5,
    ],
)
def test_garbled_text_is_noticed(text: str) -> None:
    assert is_garbled(text)


def test_ordinary_text_is_not_garbled() -> None:
    for file in [*(ROOT / "documents").glob("*.txt"), *(ROOT / "src").rglob("*.py")]:
        assert not is_garbled(file.read_text(encoding="utf-8")), file
    assert not is_garbled("")
    assert not is_garbled("\uf0b7 One\n\uf0b7 Two\n\uf0b7 Three")  # Bullets from Word.
    assert not is_garbled("कंपनी की कुल आय 78 करोड़ रुपये थी।")
