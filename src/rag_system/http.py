"""Send JSON to a model provider, and try again when that might help."""

import json
import logging
import time
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from rag_system.errors import KeyRefused, ModelUnavailable

log = logging.getLogger(__name__)

WORTH_RETRYING = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
LONGEST_WAIT_SECONDS = 20.0


class Reply(NamedTuple):
    status: int
    headers: Mapping[str, str]  # names in lower case
    body: bytes


# Sends one POST request. It raises ConnectionError if no reply comes back.
# The server uses httpx. The browser demo passes its own, because it can't open sockets.
Send = Callable[[str, dict[str, str], bytes], Reply]


def httpx_sender(timeout_seconds: float) -> Send:
    import httpx

    client = httpx.Client(timeout=timeout_seconds)

    def send(url: str, headers: dict[str, str], body: bytes) -> Reply:
        try:
            response = client.post(url, headers=headers, content=body)
        except httpx.TransportError as error:
            raise ConnectionError(type(error).__name__) from error
        names = {name.lower(): value for name, value in response.headers.items()}
        return Reply(response.status_code, names, response.content)

    return send


class JsonClient:
    def __init__(
        self,
        label: str,
        url: str,
        headers: dict[str, str],
        send: Send,
        max_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._label = label
        self._url = url.rstrip("/")
        self._headers = {"Content-Type": "application/json", **headers}
        self._send = send
        self._max_retries = max_retries
        self._sleep = sleep

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(body, ensure_ascii=False).encode()
        wait = 0.5
        for retries_left in range(self._max_retries, -1, -1):
            reply: Reply | None = None
            try:
                reply = self._send(self._url + path, self._headers, data)
            except ConnectionError as error:
                log.warning("no reply", extra={"provider": self._label, "error": str(error)})
            if reply is not None and reply.status < 300:
                return self._decode(reply.body)
            if retries_left == 0 or (reply and reply.status not in WORTH_RETRYING):
                break
            self._sleep(min(_asked_to_wait(reply) or wait, LONGEST_WAIT_SECONDS))
            wait *= 4
        raise self._problem(reply)

    def _decode(self, body: bytes) -> dict[str, Any]:
        try:
            decoded = json.loads(body)
        except ValueError:
            decoded = None
        if not isinstance(decoded, dict):
            raise ModelUnavailable(f"{self._label} sent a reply that can't be read. Try again.")
        return decoded

    def _problem(self, reply: Reply | None) -> ModelUnavailable:
        """Explain what went wrong. The provider's own message goes nowhere: it can hold secrets."""
        status = reply.status if reply else None
        log.error("model call failed", extra={"provider": self._label, "status": status})
        # Google answers 400 to a bad key, where the others answer 401.
        if status in (401, 403) or (status == 400 and reply and b"API key" in reply.body):
            return KeyRefused(f"{self._label} didn't accept the API key.")
        if status == 404:
            return ModelUnavailable(f"{self._label} doesn't offer this model with this key.")
        if status == 429:
            return ModelUnavailable(f"{self._label} is busy or the quota is used up. Try later.")
        if status is not None and status < 500:
            return ModelUnavailable(f"{self._label} turned the request down (error {status}).")
        return ModelUnavailable(f"{self._label} can't be reached right now. Try again shortly.")


def _asked_to_wait(reply: Reply | None) -> float | None:
    try:
        return max(0.0, float(reply.headers["retry-after"])) if reply else None
    except (KeyError, ValueError):
        return None
