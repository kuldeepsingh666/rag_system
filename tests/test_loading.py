import io
import sys
import time
import zlib
from pathlib import Path

import pytest

from rag_system import pdf
from rag_system.errors import UnreadableDocument, UnsupportedFileType
from rag_system.loading import clean_name, read_text, title_of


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
    assert read_text("a.TXT", b"\xef\xbb\xbfone\r\ntwo") == "one\ntwo"
    assert read_text("a.pdf", make_pdf("Hello PDF")).strip() == "Hello PDF"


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
        read_text(name, data)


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
        read_text("a.pdf", hostile)
    assert time.monotonic() - started < 10


def test_reading_a_pdf_cannot_see_api_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = tmp_path / "environment"
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\n/usr/bin/env > {seen}\necho text\n")
    fake.chmod(0o755)
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setattr("rag_system.loading.sys.executable", str(fake))
    assert read_text("a.pdf", b"") == "text\n"
    assert "secret" not in seen.read_text()


@pytest.mark.parametrize(
    ("data", "status", "output"),
    [(make_pdf("Hello PDF"), 0, b"Hello PDF"), (b"no", 1, b"The PDF is damaged or can't be read.")],
)
def test_the_reading_process(
    monkeypatch: pytest.MonkeyPatch, data: bytes, status: int, output: bytes
) -> None:
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written))
    monkeypatch.setattr("resource.setrlimit", lambda *_: None)
    assert pdf.main() == status
    assert written.getvalue().strip() == output
