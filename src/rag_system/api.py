"""The HTTP API and the web page."""

import hmac
import json
import logging
import sys
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, StringConstraints
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_system import __version__
from rag_system.catalog import describe
from rag_system.errors import RagError
from rag_system.metrics import LATENCY, REQUESTS, record
from rag_system.models import Answer, Document, ModelInfo, Passage
from rag_system.service import RagService, SearchMode
from rag_system.settings import Settings

STATIC = Path(__file__).parent / "static"
# Anyone can open these. Everything else needs a key, if there are keys.
OPEN = frozenset({"/", "/healthz", "/docs", "/docs/oauth2-redirect", "/openapi.json"})
METHODS = frozenset({"GET", "HEAD", "POST", "DELETE", "PUT", "PATCH", "OPTIONS"})
MIN_KEY_CHARS = 20
SMALL_BODY_BYTES = 64 * 1024  # far more than the longest question needs
request_id: ContextVar[str] = ContextVar("request_id", default="-")
log = logging.getLogger(__name__)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]


class AskRequest(BaseModel):
    question: Text
    model: str | None = Field(default=None, description="An id from /v1/models")


class SearchRequest(BaseModel):
    query: Text
    limit: int = Field(default=6, ge=1, le=20)
    mode: SearchMode = "hybrid"


class DocumentText(BaseModel):
    id: str
    name: str
    text: str


class Added(BaseModel):
    document: Document
    added: bool


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Extra fields passed to the logger are included."""

    standard = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "color_message"}

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id.get(),
        }
        entry |= {k: v for k, v in vars(record).items() if k not in self.standard}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


class RateLimiter:
    """A token bucket per caller, held in memory by this process."""

    def __init__(self, per_minute: int, max_callers: int = 10_000) -> None:
        self._limit = float(per_minute)
        self._max_callers = max_callers
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def wait_seconds(self, caller: str) -> float:
        """Take one token. Returns 0 if there was one, or how long until there is."""
        now = time.monotonic()
        with self._lock:
            tokens, seen = self._buckets.pop(caller, (self._limit, now))
            tokens = min(self._limit, tokens + (now - seen) * self._limit / 60)
            allowed = tokens >= 1
            self._buckets[caller] = (tokens - 1 if allowed else tokens, now)
            if len(self._buckets) > self._max_callers:
                self._buckets.popitem(last=False)
        return 0.0 if allowed else (1 - tokens) * 60 / self._limit


async def refusal(request: Request) -> Response | None:
    """Turn a request away, or return None to let it in. This runs before the body is read.

    FastAPI reads a whole upload before it runs a route's own checks. If the key were checked
    there, someone without one could still fill the server's memory and disk.
    """
    settings: Settings = request.app.state.settings
    path = request.scope["path"]
    if path not in OPEN and not path.startswith("/static/"):
        caller = request.client.host if request.client else "unknown"
        if settings.keys:
            scheme, _, sent = request.headers.get("authorization", "").partition(" ")
            sent_key = sent.strip().encode()
            matches = [hmac.compare_digest(sent_key, key.encode()) for key in settings.keys]
            if scheme.lower() != "bearer" or not any(matches):
                message = "Send a valid API key as a bearer token."
                return problem(401, "request_refused", message, {"WWW-Authenticate": "Bearer"})
            caller = f"key-{matches.index(True)}"
        elif reason := _from_elsewhere(request):
            return problem(403, "request_refused", reason)
        if wait := request.app.state.limiter.wait_seconds(caller):
            message = "Too many requests. Try again shortly."
            return problem(429, "request_refused", message, {"Retry-After": str(int(wait) + 1)})

    if "transfer-encoding" in request.headers:
        return problem(411, "request_refused", "Send the size of the body in Content-Length.")
    limit, message = SMALL_BODY_BYTES, "The request is too large."
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        # The form around a file takes some room too. The route checks the file's exact size.
        limit += settings.max_upload_mb * 1024 * 1024
        message = f"The file is larger than {settings.max_upload_mb} MB."
    if int(request.headers.get("content-length", 0)) > limit:
        async for _ in request.stream():
            pass  # Browsers only show the message below if the server hears them out first.
        return problem(413, "request_refused", message)
    return None


def _from_elsewhere(request: Request) -> str | None:
    """Why not to trust a request when there are no keys to check.

    Without keys, only this computer should get in. But any website open in its browser can
    send requests here too, so check which address was asked for and which page is asking.
    """
    host = request.headers.get("host", "")
    if not _is_this_computer(host):
        return "Without RAG_API_KEYS, this server only answers requests to localhost."
    origin = request.headers.get("origin")
    if origin is not None and origin.partition("://")[2] != host:
        return "This request came from another website."
    return None


def _is_this_computer(host: str) -> bool:
    try:
        name = urlsplit(f"//{host}").hostname or ""
        return name == "localhost" or ip_address(name).is_loopback
    except ValueError:
        return False


def get_service(request: Request) -> RagService:
    service: RagService = request.app.state.service
    return service


Service = Annotated[RagService, Depends(get_service)]
v1 = APIRouter(prefix="/v1")


@v1.post("/ask", tags=["Questions"])
def ask(body: AskRequest, service: Service) -> Answer:
    """Answer a question, with quotes checked against the documents."""
    answer = service.ask(body.question, body.model)
    record(answer)
    return answer


@v1.get("/models", tags=["Questions"])
def list_models(service: Service) -> list[ModelInfo]:
    """The models that can answer. The first one is used if a question doesn't name one."""
    return [describe(model_id) for model_id in service.models]


@v1.post("/search", tags=["Questions"])
def search(body: SearchRequest, service: Service) -> list[Passage]:
    """Find passages without writing an answer."""
    return service.search([body.query], body.limit, body.mode)


@v1.get("/documents", tags=["Documents"])
def list_documents(service: Service) -> list[Document]:
    return service.store.documents()


@v1.post("/documents", status_code=201, tags=["Documents"])
def add_document(file: UploadFile, request: Request, response: Response, service: Service) -> Added:
    """Add a .txt, .md or .pdf file. A file with the same name is replaced."""
    limit = request.app.state.settings.max_upload_mb
    data = file.file.read(limit * 1024 * 1024 + 1)
    if len(data) > limit * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {limit} MB.")
    document, added = service.add_document(file.filename or "", data)
    if not added:
        response.status_code = 200
    return Added(document=document, added=added)


@v1.get("/documents/{document_id}/text", tags=["Documents"])
def document_text(document_id: str, service: Service) -> DocumentText:
    """The full text. Citation offsets point into it."""
    document = service.store.document(document_id)
    return DocumentText(id=document.id, name=document.name, text=service.store.text(document_id))


@v1.delete("/documents/{document_id}", status_code=204, tags=["Documents"])
def delete_document(document_id: str, service: Service) -> None:
    service.delete_document(document_id)


async def observe(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Let a request in or not, and give it an id, a log line, metrics and safe headers."""
    current = uuid.uuid4().hex[:12]
    request_id.set(current)
    started = time.perf_counter()
    status = 500
    refused = None
    try:
        refused = await refusal(request)
        response = refused or await call_next(request)
        status = response.status_code
    except Exception:
        log.exception("unhandled error")
        response = problem(500, "internal_error", "Something went wrong on the server.")
    seconds = time.perf_counter() - started
    # Every new label stays in memory, so never use one that a caller can make up.
    route = "refused" if refused else getattr(request.scope.get("route"), "path", "unmatched")
    method = request.method if request.method in METHODS else "other"
    REQUESTS.labels(method, route, status).inc()
    LATENCY.labels(method, route).observe(seconds)
    if route != "/healthz":
        log.info(
            "request",
            extra={
                "method": method,
                "route": route,
                "status": status,
                "ms": round(seconds * 1000),
            },
        )
    response.headers["X-Request-ID"] = current
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    # After an update, the browser asks for the new files instead of showing the ones it kept.
    response.headers.setdefault("Cache-Control", "no-cache")
    if route == "/":
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
    return response


def problem(
    status: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    error = {"code": code, "message": message, "request_id": request_id.get()}
    return JSONResponse({"error": error}, status, headers=headers)


def create_app(settings: Settings | None = None, service: RagService | None = None) -> FastAPI:
    settings = settings or Settings()
    if settings.environment == "production" and not settings.keys:
        raise RagError("Set RAG_API_KEYS, or RAG_ENVIRONMENT=development to run without keys.")
    if settings.environment == "production" and min(map(len, settings.keys)) < MIN_KEY_CHARS:
        raise RagError(
            f"Every key in RAG_API_KEYS needs at least {MIN_KEY_CHARS} characters, so it can't be "
            "guessed. Make one with: openssl rand -hex 32"
        )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("rag_system")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or RagService.from_settings(settings)
        ready: RagService = app.state.service
        embedder = ready.embedder.id if ready.embedder else "none"
        log.info("ready", extra={"models": list(ready.models), "embedding_model": embedder})
        if not settings.keys:
            log.warning("no RAG_API_KEYS: anyone who can reach this port can use the server")
        yield

    # The docs page runs scripts from another site, so production doesn't serve it.
    docs = settings.environment == "development"
    app = FastAPI(
        title="rag_system",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.settings = settings
    app.state.limiter = RateLimiter(settings.requests_per_minute)
    app.middleware("http")(observe)
    app.include_router(v1)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/healthz", tags=["Operations"])
    def health(service: Service) -> dict[str, str | int]:
        """Reads the database, so it fails if the service can't."""
        return {"status": "ok", "revision": service.store.revision()}

    @app.get("/metrics", tags=["Operations"])
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(RagError)
    async def on_rag_error(_: Request, error: RagError) -> JSONResponse:
        return problem(error.status, error.code, str(error))

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(_: Request, error: StarletteHTTPException) -> JSONResponse:
        headers = dict(error.headers) if error.headers else None
        return problem(error.status_code, "request_refused", str(error.detail), headers)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        first = error.errors()[0]
        field = ".".join(str(part) for part in first["loc"] if part != "body")
        return problem(422, "invalid_request", f"{field}: {first['msg']}".lstrip(": "))

    return app
