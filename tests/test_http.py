import httpx
import pytest

from rag_system.errors import KeyRefused, ModelUnavailable
from rag_system.http import JsonClient, Reply, httpx_sender


class Provider:
    """Gives the prepared replies in order. An exception is raised instead of returned."""

    def __init__(self, *replies: Reply | Exception) -> None:
        self.replies = list(replies)
        self.sent: list[tuple[str, dict[str, str], bytes]] = []
        self.waits: list[float] = []

    def __call__(self, url: str, headers: dict[str, str], body: bytes) -> Reply:
        self.sent.append((url, headers, body))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def client(self, max_retries: int = 2) -> JsonClient:
        url = "https://api.test/v1/"
        return JsonClient("Acme", url, {"X-Key": "k"}, self, max_retries, self.waits.append)


OK = Reply(200, {}, b'{"fine": true}')
BUSY = Reply(429, {}, b"")


def test_sends_json_and_returns_json() -> None:
    provider = Provider(OK)
    assert provider.client().post("/do", {"text": "héllo"}) == {"fine": True}
    url, headers, body = provider.sent[0]
    assert url == "https://api.test/v1/do"
    assert headers == {"Content-Type": "application/json", "X-Key": "k"}
    assert body.decode() == '{"text": "héllo"}'


def test_tries_again_after_problems_that_pass() -> None:
    provider = Provider(ConnectionError("reset"), Reply(503, {}, b""), OK)
    assert provider.client().post("/do", {}) == {"fine": True}
    assert provider.waits == [0.5, 2.0]


@pytest.mark.parametrize(("asked", "waited"), [("7", 7.0), ("900", 20.0), ("soon", 0.5)])
def test_waits_as_long_as_the_provider_asks_within_reason(asked: str, waited: float) -> None:
    provider = Provider(Reply(429, {"retry-after": asked}, b""), OK)
    provider.client().post("/do", {})
    assert provider.waits == [waited]


def test_gives_up_after_the_last_retry() -> None:
    provider = Provider(BUSY, BUSY, BUSY)
    with pytest.raises(ModelUnavailable, match="quota"):
        provider.client().post("/do", {})
    assert len(provider.sent) == 3


@pytest.mark.parametrize(
    ("reply", "error", "message"),
    [
        (Reply(401, {}, b""), KeyRefused, "didn't accept the API key"),
        (Reply(403, {}, b""), KeyRefused, "didn't accept the API key"),
        (Reply(400, {}, b"API key not valid."), KeyRefused, "didn't accept the API key"),
        (Reply(400, {}, b"bad schema"), ModelUnavailable, "error 400"),
        (Reply(404, {}, b""), ModelUnavailable, "doesn't offer this model"),
    ],
)
def test_problems_that_stay_are_explained_at_once(
    reply: Reply, error: type[Exception], message: str
) -> None:
    provider = Provider(reply)
    with pytest.raises(error, match=message):
        provider.client().post("/do", {})
    assert provider.waits == []


def test_provider_messages_are_not_passed_on() -> None:
    provider = Provider(Reply(400, {}, b"secret detail"))
    with pytest.raises(ModelUnavailable) as caught:
        provider.client().post("/do", {})
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize("body", [b"<html>", b"[]", b""])
def test_unreadable_reply(body: bytes) -> None:
    with pytest.raises(ModelUnavailable, match="can't be read"):
        Provider(Reply(200, {}, body)).client().post("/do", {})


def test_httpx_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/down":
            raise httpx.ConnectError("refused")
        return httpx.Response(418, headers={"Retry-After": "1"}, content=request.content)

    make = httpx.Client
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout: make(transport=transport))
    send = httpx_sender(5)
    reply = send("https://api.test/", {}, b"hi")
    assert (reply.status, reply.headers["retry-after"], reply.body) == (418, "1", b"hi")
    with pytest.raises(ConnectionError):
        send("https://api.test/down", {}, b"")
