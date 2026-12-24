# rag_system

[![CI](https://github.com/kuldeepsingh666/rag_system/actions/workflows/ci.yml/badge.svg)](https://github.com/kuldeepsingh666/rag_system/actions/workflows/ci.yml)

Ask questions about your documents and get answers you can check. Every quote is matched word for word against its source before you see it. If the documents don't have the answer, it says so.

![A question, the quotes that answer it, and the source document with the quote highlighted](docs/screenshot.png)

## Try it without an API key

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/kuldeepsingh666/rag_system
cd rag_system
cp .env.example .env
uv run rag ingest documents
uv run rag serve
```

Open http://localhost:8000 and ask "Which firm led the Series B round?". The `documents` folder holds 18 sample files about a made-up company.

Without a key, the app only quotes the closest matching lines. To get written answers, set `RAG_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`, delete the `data` folder, and ingest the documents again. With Docker, use `docker compose up --build`.

## How it works

```mermaid
flowchart LR
  Q[Question] --> P[Plan searches]
  P --> R[Keyword and vector search]
  R --> W[Write answer with quotes]
  W --> C{Quotes and numbers match?}
  C -- yes --> A[Answer]
  C -- no, first time --> W
  C -- no, second time --> D[Leave out what failed]
```

1. **Plan.** The model turns a question with several parts into up to three searches. The original question is always searched too.
2. **Search.** BM25 finds exact words and FAISS finds similar meaning. Reciprocal rank fusion combines the two lists by position, because their scores can't be compared.
3. **Write.** The model returns short statements, each with a quote and a passage number, in a strict JSON schema.
4. **Check.** Plain string matching confirms that each quote is in the passage, and that every number in a statement is in a passage it cites. A failed statement goes back to the model once. If it fails again, it's left out.

The steps are a LangGraph graph in [`service.py`](src/rag_system/service.py). The check is in [`verify.py`](src/rag_system/verify.py).

**What the check can't do:** it proves that a quote is real, not that the quote supports the sentence next to it. That's why the page shows each quote in its document.

## API

Interactive docs are at `/docs`.

```bash
curl localhost:8000/v1/ask \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"question": "Which firm led the Series B round?"}'
```

| Request | What it does |
| --- | --- |
| `POST /v1/ask` | Answers a question, with quotes and their positions |
| `POST /v1/search` | Finds passages without writing an answer |
| `GET /v1/documents` | Lists documents |
| `POST /v1/documents` | Adds a `.txt`, `.md` or `.pdf` file, or replaces one with the same name |
| `GET /v1/documents/{id}/text` | Returns the full text that quote positions refer to |
| `DELETE /v1/documents/{id}` | Deletes a document |
| `GET /healthz` | Health check, no key needed |
| `GET /metrics` | Prometheus metrics |

## Evaluation

[`evals/questions.jsonl`](evals/questions.jsonl) has 40 questions: 32 that the sample documents answer and 8 that they don't. Each answerable question lists the exact text that has to be found, and a test confirms that this text really is in the documents.

```bash
uv run rag eval --answers
```

Results without an API key, using the top 6 passages:

| Search | Evidence found | First useful result (MRR) |
| --- | --- | --- |
| Keyword | 87.5% | 0.81 |
| Vector (offline stand-in) | 84.4% | 0.63 |
| Hybrid | 87.5% | 0.73 |
| Hybrid with planning | 89.1% | 0.74 |

What these numbers say:

- **Hybrid search doesn't beat keyword search here.** The offline embeddings compare spelling, not meaning, so they add little. Real embeddings should help most with reworded questions, but I haven't measured that yet.
- **Reworded questions are the weak spot.** Only half of their evidence is found, against all of it for the other kinds. "How many days of holiday do staff get?" shares almost no words with "Paid Time Off: 20 days per year".
- **Offline answers are a stand-in.** They include every expected fact for 34% of answerable questions and decline 75% of unanswerable ones.

CI fails if hybrid search finds less than 85% of the evidence.

## Settings

Set these as environment variables or in `.env`. The full list is in [`settings.py`](src/rag_system/settings.py).

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_PROVIDER` | `openai` | `openai`, or `offline` to run without a key |
| `OPENAI_API_KEY` | | Needed for `openai` |
| `RAG_ENVIRONMENT` | `production` | `production` won't start without `RAG_API_KEYS` |
| `RAG_API_KEYS` | | Comma-separated keys for callers |
| `RAG_CHAT_MODEL` | `gpt-6-luna` | Must support structured outputs |
| `RAG_REASONING_EFFORT` | `low` | Leave empty for models without reasoning |
| `RAG_EMBEDDING_MODEL` | `text-embedding-3-small` | Changing it means ingesting again |
| `RAG_DATABASE` | `data/rag.db` | The only file to back up |
| `RAG_REQUESTS_PER_MINUTE` | `60` | Per key, or per address without keys |
| `RAG_MAX_UPLOAD_MB` | `10` | |

## Design choices

- **One SQLite file holds everything.** Search indexes are rebuilt from it in memory, so a crash can't leave them out of step. It also replaces a pickle file, which could run code when loaded.
- **Passages are exact slices of the document.** That's what makes it possible to point at a quote's real position.
- **Questions never go into the logs.** Logs are JSON lines with a request ID, route, status and time.

## Limits

- It suits one server and thousands of documents, not millions. Every search index lives in memory.
- The rate limit is counted per process. Behind a proxy without API keys, all callers share one address.
- Scanned PDFs need OCR first.
- All API keys have the same access, and all documents are visible to every caller.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

Tests run without a network. The OpenAI client is tested against a fake server.

This project started as a notebook, kept in [`notebooks/original_prototype.ipynb`](notebooks/original_prototype.ipynb) with its results. The code it used is in [the first commit](https://github.com/kuldeepsingh666/rag_system/tree/3bdd48f74e385306249670f80cf4c9bd1da29a57).
