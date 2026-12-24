"""Prometheus metrics, served at /metrics."""

from prometheus_client import Counter, Histogram

REQUESTS = Counter("rag_http_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram("rag_http_request_seconds", "HTTP request time", ["method", "route"])
ANSWERS = Counter("rag_answers_total", "Questions answered or declined", ["status"])
REMOVED = Counter("rag_statements_removed_total", "Statements removed because a check failed")
TOKENS = Counter("rag_model_tokens_total", "Tokens used", ["model", "direction"])
