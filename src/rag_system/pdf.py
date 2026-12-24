"""Read the text of a PDF.

`loading` runs this file as a separate process, with limits on time and memory, because a small
PDF can be made to take hours or many gigabytes to read.
"""

import io
import sys
from contextlib import suppress

from rag_system.errors import UnreadableDocument

MEMORY_BYTES = 1024**3


def extract(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableDocument("The PDF is password protected.")
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except (PyPdfError, ValueError, KeyError, TypeError, OSError, RecursionError) as error:
        raise UnreadableDocument("The PDF is damaged or can't be read.") from error


def main() -> int:
    if sys.platform != "win32":
        import resource

        with suppress(ValueError, OSError):  # macOS doesn't offer this limit.
            resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    try:
        output, status = extract(sys.stdin.buffer.read()), 0
    except UnreadableDocument as error:
        output, status = str(error), 1
    sys.stdout.buffer.write(output.encode("utf-8", "replace"))
    return status


if __name__ == "__main__":
    sys.exit(main())
