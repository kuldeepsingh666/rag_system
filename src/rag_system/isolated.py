"""Read a file in a process of its own, with limits on time and memory.

A small PDF can be made to take hours or many gigabytes to read. In a separate process, it can't
take the server down with it.
"""

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from contextlib import suppress
from typing import Any

from rag_system.errors import UnreadableDocument

log = logging.getLogger(__name__)


def read_apart(module: str, data: bytes, *arguments: str, seconds: float) -> Any:
    """Send a file to one of this package's modules, and return what it read."""
    # The process gets none of this one's settings, because those include API keys.
    environment = {name: os.environ[name] for name in ("SYSTEMROOT",) if name in os.environ}
    try:
        done = subprocess.run(  # noqa: S603 - it only ever runs this package's own modules
            [sys.executable, "-m", module, *arguments],
            input=data,
            capture_output=True,
            env=environment,
            timeout=seconds,
        )
        reply = json.loads(done.stdout)
    except subprocess.TimeoutExpired as error:
        log.warning("reading a file took too long", extra={"reader": module})
        raise UnreadableDocument("The PDF takes too long to read. Try splitting it.") from error
    except ValueError as error:  # The process crashed, or ran out of memory.
        log.warning("reading a file failed", extra={"reader": module, "status": done.returncode})
        raise UnreadableDocument("The PDF is damaged or can't be read.") from error
    if "error" in reply:
        raise UnreadableDocument(reply["error"])
    return reply["result"]


def answer(read: Callable[[bytes], Any], memory_bytes: int) -> int:
    """The other end: read the file on standard input, and write the result as JSON."""
    if sys.platform != "win32":
        import resource

        with suppress(ValueError, OSError):  # macOS doesn't offer this limit.
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    try:
        reply = {"result": read(sys.stdin.buffer.read())}
    except UnreadableDocument as error:
        reply = {"error": str(error)}
    sys.stdout.write(json.dumps(reply))
    return 0
