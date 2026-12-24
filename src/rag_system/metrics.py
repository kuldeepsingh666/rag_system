"""Prometheus metrics, served at /metrics."""

from prometheus_client import Counter, Histogram

from rag_system.models import Answer

REQUESTS = Counter("rag_http_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram("rag_http_request_seconds", "HTTP request time", ["method", "route"])
ANSWERS = Counter("rag_answers_total", "Questions answered or declined", ["model", "status"])
REMOVED = Counter("rag_statements_removed_total", "Statements that failed a check", ["model"])
TOKENS = Counter("rag_model_tokens_total", "Tokens used", ["model", "direction"])


def record(answer: Answer) -> None:
    ANSWERS.labels(answer.model, answer.status).inc()
    REMOVED.labels(answer.model).inc(answer.removed_statements)
    TOKENS.labels(answer.model, "input").inc(answer.usage.input_tokens)
    TOKENS.labels(answer.model, "output").inc(answer.usage.output_tokens)
