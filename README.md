# rag_system

[![CI](https://github.com/kuldeepsingh666/rag_system/actions/workflows/ci.yml/badge.svg)](https://github.com/kuldeepsingh666/rag_system/actions/workflows/ci.yml)

Ask questions about your documents and get answers you can check. Every quote is matched word for word against its source before you see it. When the documents don't have the answer, it's built to say so.

**[Try the live demo](https://kuldeepsingh666.github.io/rag_system/)** in your browser, with no sign-up or API key.

Choose from OpenAI, Claude and Gemini models, or your own server. It also works without an AI model, by quoting the closest matching paragraphs. Scanned PDFs work too.

[![A question, the quotes that answer it, and the source document with the quote highlighted](docs/screenshot.png)](https://kuldeepsingh666.github.io/rag_system/)

## Run it on your computer

You need [uv](https://docs.astral.sh/uv/). You don't need an API key to start.

```bash
git clone https://github.com/kuldeepsingh666/rag_system
cd rag_system
cp .env.example .env
uv run rag ingest documents
uv run rag serve
```

Open http://localhost:8000 and ask "Which firm led the Series B round?". The `documents` folder holds 18 sample files about a made-up company.

Without a key, the app only quotes the closest matching paragraphs. For written answers, add a key to `.env` and start it again. With an OpenAI or Google key, also run `uv run rag reindex` once, to turn on search by meaning. With Docker, use `docker compose up --build`.

## Models

| Provider | Key | Models |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `openai/gpt-6-luna`, `openai/gpt-6.2-sol`, `openai/gpt-6.3-astra` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic/claude-haiku-5-5`, `anthropic/claude-sonnet-5-6`, `anthropic/claude-opus-5-6`, `anthropic/claude-fable-5-2` |
| Google | `GEMINI_API_KEY` | `google/gemini-helium`, `google/gemini-4-neon`, `google/gemini-4-carbon` |
| Your own server | `RAG_CUSTOM_URL` | `custom/<name>`, for Ollama, vLLM or anything else with OpenAI's API |
| None | | `offline/quoting` |

Every model you have a key for appears in the page's menu. Set `RAG_CHAT_MODELS` to offer only some, or to use a model that isn't in this list. To add one for good, add a line to [`catalog.py`](src/rag_system/catalog.py).

To choose between models, score them on the same questions. This prints how often each one is right, how often it correctly declines, how many statements failed a check, and its average time and tokens:

```bash
uv run rag eval --model openai/gpt-6-luna --model anthropic/claude-haiku-5-5
```

## Scanned PDFs

[pypdf](https://github.com/py-pdf/pypdf) reads the text in a PDF. It can't read pages that are pictures, such as scans. It also gets nonsense from pages whose fonts don't say which letter is which, where "Press" comes out as "3UHVV". The app notices both, and has a second reader look at just those pages.

| | Server | Browser demo |
| --- | --- | --- |
| Second reader | [Docling](https://github.com/docling-project/docling.rs) | [Tesseract](https://github.com/naptha/tesseract.js) |
| Extra size | 300 MB installed | 5 MB to download |
| Words read correctly | 99% | 99% |
| Table rows kept whole, with the right amounts | 92% | 98% |
| Time for a page, on two processor cores | 5 seconds | 2 seconds |

The scores are from 22 test scans, made from known English text with added tilt, shadows and noise. Sixteen of them are invoices with random amounts, where Docling's mistakes are mostly a comma read as a period in small print. Docling has a browser version too, but it's a 120 MB download and needs about 1 GB of memory, which is too much for a phone.

The Docker image includes Docling. Without Docker, set it up once, and try it on the sample:

```bash
uv sync --extra scans
uv run rag setup-scans
uv run rag ingest demo/scanned_invoice.pdf
uv run rag ask "How long is the warranty on the desks?"
```

- **Pages are straightened first.** On the tilted invoices, Docling put some amounts on the wrong row. Straightening took it from 64% of rows right to 92%.
- **Unclear pages are left out.** The page and the API say which ones, instead of filling the search with wrong words.
- **Text from a scan is marked as such,** because a letter or an amount can still be wrong.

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
2. **Search.** BM25 finds exact words and FAISS finds similar meaning. Reciprocal rank fusion combines the two lists by position, because their scores can't be compared. Without an embedding model, only BM25 runs.
3. **Write.** The model returns short statements, each with a quote and a passage number, in a strict JSON schema.
4. **Check.** Plain string matching confirms that each quote is in the passage, and that every number in a statement is in a passage it cites. A failed statement goes back to the model once. If it fails again, it's left out.

The steps are a LangGraph graph in [`service.py`](src/rag_system/service.py). The check is in [`verify.py`](src/rag_system/verify.py), and it treats every model the same.

**What the check can't do:** it proves that a quote is real, not that the quote supports the sentence next to it. That's why the page shows each quote in its document.

## Browser demo

The same Python code also runs inside a web page, so [the live demo](https://kuldeepsingh666.github.io/rag_system/) needs no server and any static host will do. To build it yourself:

```bash
python3 scripts/build_demo.py
python3 -m http.server -d site
```

- **GitHub Pages:** in Settings, then Pages, set Source to "GitHub Actions". Then run the "Browser demo" workflow, or push to `main`.
- **Cloudflare:** run `npx wrangler deploy`. For Cloudflare Pages, use the build command `python3 scripts/build_demo.py` and the output folder `site`.

Visitors get quotes without a key, or use their own key for written answers. A key stays in the tab's memory, and the page's security policy only lets it reach OpenAI, Anthropic, Google and the site itself.

The demo differs from the server in three ways, because FAISS, LangGraph and Docling don't suit a browser. Search is by keyword only, [a small stand-in](src/rag_system/graph.py) runs the graph, and [Tesseract](demo/scans.js) reads scans. The tests run the pipeline on both.

## API

In development, interactive docs are at `/docs`.

```bash
curl localhost:8000/v1/ask \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"question": "Which firm led the Series B round?", "model": "openai/gpt-6-luna"}'
```

| Request | What it does |
| --- | --- |
| `POST /v1/ask` | Answers a question, with quotes, their positions, time and tokens |
| `POST /v1/search` | Finds passages without writing an answer |
| `GET /v1/models` | Lists the models a question can choose |
| `GET /v1/documents` | Lists documents |
| `POST /v1/documents` | Adds a `.txt`, `.md` or `.pdf` file, or replaces one with the same name. Says which pages were scans, and which couldn't be read |
| `GET /v1/documents/{id}/text` | Returns the full text that quote positions refer to |
| `DELETE /v1/documents/{id}` | Deletes a document |
| `GET /healthz` | Health check, no key needed |
| `GET /metrics` | Prometheus metrics |

## Evaluation

[`evals/questions.jsonl`](evals/questions.jsonl) has 40 questions: 32 that the sample documents answer and 8 that they don't. Each answerable question lists the exact text that has to be found, and a test confirms that this text really is in the documents.

Results so far are without any AI model, using the top 6 passages:

| Measure | Result |
| --- | --- |
| Evidence found by keyword search | 87.5% |
| First useful result (MRR) | 0.81 |
| Quotes-only answers with every expected fact | 50.0% |
| Unanswerable questions declined | 100% |

- **Reworded questions are the weak spot.** Keyword search finds only half of their evidence, against all of it for the other kinds. "How many days of holiday do staff get?" shares almost no words with "Paid Time Off: 20 days per year". Embeddings should help most here, but I haven't measured that yet.
- **Quotes-only answers are a stand-in.** They can't combine facts or rephrase, or tell whether a quote answers the question. On 60 more questions, written after its rules were final, it quoted the right fact for 23 of the 30 that the documents answer, and turned down 29 of the 30 that they don't, such as "Who sang Bohemian Rhapsody?". Use this mode to try the app, not to judge it.

CI fails if keyword search finds less than 85% of the evidence.

## Settings

Set these as environment variables or in `.env`. The full list is in [`settings.py`](src/rag_system/settings.py).

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_CHAT_MODELS` | every model with a key | Comma-separated ids. The first is the default |
| `RAG_EMBEDDING_MODEL` | OpenAI's or Google's, if there is a key | An id, or `none`. After changing it, run `rag reindex` |
| `RAG_REASONING_EFFORT` | `low` | `low`, `medium` or `high`. Leave it empty for each model's own default |
| `RAG_ENVIRONMENT` | `production` | `production` won't start without `RAG_API_KEYS` and a model. `development` needs neither |
| `RAG_API_KEYS` | | Comma-separated keys for callers of this app, each at least 20 characters. Make one with `openssl rand -hex 32` |
| `RAG_DATABASE` | `data/rag.db` | The only file to back up |
| `RAG_DOCLING_MODELS` | `data/docling` | Where `rag setup-scans` puts the models that read scans |
| `RAG_REQUESTS_PER_MINUTE` | `60` | Per key, or per address without keys |
| `RAG_MAX_UPLOAD_MB` | `10` | |

## Security

- The server checks the key and the size of a request before it reads any of it.
- Without keys, it only answers requests to `localhost`, and refuses ones that another website sends.
- PDFs are read in a separate process that isn't given your API keys, and is stopped after 60 seconds or 1 GB of memory. Scans get 5 minutes and 6 GB, one file at a time.
- Docling's models come from one fixed release, and each file is checked against its SHA-256. Nothing is downloaded while the app runs.
- Everyone with a key can read, add and delete every document, and spend your model credit.
- The server only speaks HTTP. On the internet, put it behind a proxy that adds HTTPS.

## Design choices

- **One SQLite file holds everything.** Search indexes are rebuilt from it in memory, so a crash can't leave them out of step. It also replaces a pickle file, which could run code when loaded.
- **Passages are exact slices of the document.** That's what makes it possible to point at a quote's real position.
- **Providers are called over plain HTTP,** without their libraries. Two message formats cover every model, and the same code runs on a server and in a browser.
- **Questions never go into the logs.** Logs are JSON lines with a request ID, route, status and time.

## Limits

- It suits one server and thousands of documents, not millions. Every search index lives in memory.
- The rate limit is counted per process. Behind a proxy without API keys, all callers share one address.
- Handwriting can't be read. The demo's reader only knows English, and Docling's hasn't been tested on other languages.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
python3 scripts/build_demo.py && uv run --group browser python demo/check.py
```

Tests run without a network, and the ones that need Docling are skipped until it's set up. They check the messages sent to each provider against its documentation, but no test calls a real provider.

This project started as a notebook, kept in [`notebooks/original_prototype.ipynb`](notebooks/original_prototype.ipynb) with its results. The code it used is in [the first commit](https://github.com/kuldeepsingh666/rag_system/tree/9ed47c77faf76a686a21f3ca20af7ed1efcbfea9957ebd732e22022459cc2ee2).

## License

This project is under the [Apache License 2.0](LICENSE). Its fonts, Source Sans and Source Serif, are under the [SIL Open Font License](src/rag_system/static/fonts/OFL.txt). The browser demo includes [Pyodide](https://github.com/pyodide/pyodide), under the Mozilla Public License 2.0, and [PDF.js](https://github.com/mozilla/pdf.js) and Tesseract, under the Apache License 2.0.
