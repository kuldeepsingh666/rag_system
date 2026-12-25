FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy RAG_DOCLING_MODELS=/app/docling
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra scans --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra scans --no-editable && .venv/bin/rag setup-scans

FROM python:3.13-slim
RUN useradd --uid 10001 --create-home app && mkdir /data && chown app /data
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/docling /app/docling
ENV PATH="/app/.venv/bin:$PATH" RAG_DATABASE=/data/rag.db RAG_DOCLING_MODELS=/app/docling
WORKDIR /app
USER app
VOLUME /data
EXPOSE 8000
HEALTHCHECK --start-period=20s --interval=30s CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"]
CMD ["rag", "serve", "--host", "0.0.0.0"]
