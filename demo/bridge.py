"""The Python side of the browser demo.

It answers the same requests as the HTTP API, for a page that has no server. The search,
the checks and the pipeline are the ones the server uses. Three things differ, because FAISS,
LangGraph and Docling don't run in a browser. Search is by keyword, SmallGraph runs the steps,
and the page reads scans itself, in scans.js.
"""

import json
from pathlib import Path
from typing import Any

from js import XMLHttpRequest
from pyodide.ffi import JsException, to_js

from rag_system.catalog import PROVIDERS, Access, build_model, describe
from rag_system.errors import KeyRefused, RagError
from rag_system.http import Reply
from rag_system.quoting import QuotingModel
from rag_system.service import RagService

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
OFFERED = ("openai", "anthropic", "google")

keys: dict[str, str] = {}
service = RagService(Path("/tmp/rag.db"), [QuotingModel()])  # noqa: S108


def send(url: str, headers: dict[str, str], body: bytes) -> Reply:
    """Make a blocking request. That is only allowed off the main thread, where this runs."""
    request = XMLHttpRequest.new()
    request.open("POST", url, False)
    for name, value in headers.items():
        request.setRequestHeader(name, value)
    try:
        request.send(to_js(body))
    except JsException as error:
        raise ConnectionError(str(error)) from error
    return Reply(request.status, {}, request.responseText.encode())


def set_key(provider: str, key: str) -> None:
    """Keep the visitor's own key for this visit, and build that provider's models with it."""
    keys[provider] = key
    # Anthropic only accepts calls from a web page that says it means to make them.
    extra = {"anthropic": {"anthropic-dangerous-direct-browser-access": "true"}}
    access = Access(keys, send, max_retries=1, extra_headers=extra.get(provider, {}))
    for name in PROVIDERS[provider].models:
        model = build_model(f"{provider}/{name}", access)
        service.models[model.id] = model


def add_samples(documents: str) -> None:
    for name, text in json.loads(documents).items():
        service.add_document(name, text.encode())


class PagesToRead(Exception):
    def __init__(self, pages: list[int]) -> None:
        self.pages = pages


def add(name: str, data: bytes, read: dict[str, str] | None) -> dict[str, Any]:
    """Add a file. If it has scanned pages, the page reads those and then sends it again."""

    def read_scans(_: bytes, pages: list[int]) -> dict[int, str]:
        if read is None:
            raise PagesToRead(pages)
        return {int(number): text for number, text in read.items()}

    if len(data) > MAX_UPLOAD_BYTES:
        raise RagError("The file is larger than 10 MB.")
    service.read_scans = read_scans
    try:
        document, added = service.add_document(name, data)
    except PagesToRead as needed:
        return {"pages_to_read": needed.pages}
    return {"document": document.model_dump(mode="json"), "added": added}


def ask(question: str, model_id: str) -> dict[str, Any]:
    provider = model_id.partition("/")[0]
    if provider in OFFERED and provider not in keys:
        return {"needs_key": provider, "label": PROVIDERS[provider].label}
    if len(question.strip()) < 3:
        raise RagError("Write a longer question.")
    try:
        return service.ask(question.strip(), model_id).model_dump(mode="json")
    except KeyRefused as error:
        del keys[provider]
        return {"needs_key": provider, "label": PROVIDERS[provider].label, "refused": str(error)}


def route(method: str, path: str, body: Any) -> Any:
    match method, path.strip("/").split("/"):
        case "GET", ["models"]:
            offered = [f"{name}/{model}" for name in OFFERED for model in PROVIDERS[name].models]
            return [describe(id).model_dump() for id in (QuotingModel.id, *offered)]
        case "POST", ["ask"]:
            return ask(body["question"], body["model"])
        case "POST", ["documents"]:
            return add(body["name"], bytes(body["data"]), body.get("read"))
        case "GET", ["documents"]:
            return [document.model_dump(mode="json") for document in service.store.documents()]
        case "GET", ["documents", document_id, "text"]:
            document = service.store.document(document_id)
            return {"name": document.name, "text": service.store.text(document_id)}
        case "DELETE", ["documents", document_id]:
            return service.delete_document(document_id)
    raise RagError(f"Nothing answers {method} {path}.")


def handle(method: str, path: str, body: Any) -> str:
    """Answer one request from the page, as JSON."""
    try:
        return json.dumps({"result": route(method, path, body.to_py() if body else None)})
    except RagError as error:
        return json.dumps({"error": str(error)})
