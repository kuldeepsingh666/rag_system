import pytest

from rag_system.errors import UnreadableDocument, UnsupportedFileType
from rag_system.loading import clean_name, read_text, title_of


def make_pdf(text: str) -> bytes:
    """The smallest valid PDF: one page with one line on it."""
    stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%b\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    body, offsets = b"%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += b"%d 0 obj%b endobj\n" % (number, content)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return (
        body
        + b"xref\n0 6\n0000000000 65535 f \n"
        + table
        + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % len(body)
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
