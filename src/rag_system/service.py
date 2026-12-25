"""The application itself: add documents, search them, answer questions."""

import hashlib
import logging
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from rag_system.catalog import choose_embedder, choose_models
from rag_system.chunking import split_text
from rag_system.embeddings import Embedder
from rag_system.errors import EmbeddingMismatch, NotConfigured, UnknownModel, UnreadableDocument
from rag_system.graph import END, START, StateGraph
from rag_system.llm import LanguageModel
from rag_system.loading import ReadScans, clean_name, read_file, title_of
from rag_system.models import Answer, Document, Draft, Passage, Statement, Tuning, Usage
from rag_system.quoting import QuotingModel
from rag_system.search import SearchIndex, fuse
from rag_system.store import Store, StoredChunk
from rag_system.verify import verify

if TYPE_CHECKING:
    from rag_system.settings import Settings

log = logging.getLogger(__name__)

SearchMode = Literal["hybrid", "keyword", "vector"]
MAX_ATTEMPTS = 2
NO_ANSWER = "The documents don't contain enough information to answer this."


class AskState(TypedDict, total=False):
    question: str
    model: LanguageModel
    searches: list[str]
    passages: list[Passage]
    draft: Draft
    statements: list[Statement]
    problems: list[str]
    attempts: int
    usage: Usage


def embed_chunks(embedder: Embedder | None, chunks: Sequence[StoredChunk]) -> list[bytes]:
    if embedder is None:
        return [b""] * len(chunks)
    # The title goes with each passage, so "Pricing" is found as "InsightEngine pricing".
    vectors = embedder.embed([f"{chunk.title}\n{chunk.text}" for chunk in chunks])
    return [vector.tobytes() for vector in vectors]


def match_vectors(store: Store, embedder: Embedder | None, rebuild: bool = False) -> int:
    """Make sure stored vectors and new ones come from the same model.

    Vectors from different models can't be compared. Returns how many were rebuilt.
    """
    wanted, stored = embedder.id if embedder else "", store.embedder()
    if wanted == stored:
        return 0
    chunks = store.load()[1]
    if chunks and not rebuild:
        raise EmbeddingMismatch(
            f"The documents were indexed with {stored or 'no embedding model'}, but the settings "
            f"ask for {wanted or 'none'}. Run `rag reindex` to index them again."
        )
    store.replace_vectors(wanted, embed_chunks(embedder, chunks))
    return len(chunks)


class RagService:
    def __init__(
        self,
        database: Path,
        models: Sequence[LanguageModel],
        embedder: Embedder | None = None,
        tuning: Tuning | None = None,
        read_scans: ReadScans | None = None,
    ) -> None:
        self.models = {model.id: model for model in models}
        self.embedder = embedder
        self.tuning = tuning or Tuning()
        self.read_scans = read_scans
        self.store = Store(database)
        match_vectors(self.store, embedder)
        self._loading = threading.Lock()
        self._index = SearchIndex(*self.store.load())
        self._graph = self._build_graph()

    @classmethod
    def from_settings(cls, settings: "Settings") -> "RagService":
        """Build the service with every model the settings allow."""
        from rag_system.scans import scan_reader  # It can't be imported in the browser demo.

        access = settings.access()
        models = choose_models(settings.chat_models, access)
        if not models:
            if settings.environment == "production":
                from rag_system.settings import NO_MODEL

                raise NotConfigured(NO_MODEL)
            models = [QuotingModel()]
        embedder = choose_embedder(settings.embedding_model, access)
        read_scans = scan_reader(settings.docling_models)
        return cls(settings.database, models, embedder, settings, read_scans)

    # Models

    @property
    def default_model(self) -> str:
        return next(iter(self.models))

    def model(self, model_id: str | None) -> LanguageModel:
        found = self.models.get(model_id or self.default_model)
        if found is None:
            choices = ", ".join(self.models)
            raise UnknownModel(f"There is no model {model_id!r} here. Choose from: {choices}.")
        return found

    # Documents

    def add_document(self, name: str, data: bytes) -> tuple[Document, bool]:
        """Add a file. Returns the document, and False if it was already there unchanged."""
        name = clean_name(name)
        if not name:
            raise UnreadableDocument("The file needs a name.")
        document_id = hashlib.sha256(name.encode() + b"\0" + data).hexdigest()[:16]
        if self.store.has(document_id, name):
            document = self.store.document(document_id)
            # A file with unread pages is worth another try, in case scans can be read now.
            if not (document.unread_pages and self.read_scans):
                return document, False
        contents = read_file(name, data, self.read_scans)
        text = contents.text
        title = title_of(text)
        spans = split_text(text, self.tuning.chunk_chars, self.tuning.chunk_overlap_chars)
        chunks = [
            StoredChunk(document_id, name, title, text[s.start : s.end], s.start, s.end)
            for s in spans
        ]
        vectors = embed_chunks(self.embedder, chunks)
        self.store.save(document_id, name, title, contents, spans, vectors)
        log.info("document saved", extra={"document": name, "chunks": len(spans)})
        return self.store.document(document_id), True

    def delete_document(self, document_id: str) -> None:
        self.store.delete(document_id)

    # Search

    def index(self) -> SearchIndex:
        """The current index, reloaded if this or another process changed the store."""
        if self._index.revision != self.store.revision():
            with self._loading:
                if self._index.revision != self.store.revision():
                    self._index = SearchIndex(*self.store.load())
        return self._index

    def search(
        self, queries: Sequence[str], k: int | None = None, mode: SearchMode = "hybrid"
    ) -> list[Passage]:
        """Find passages. Without an embedding model, every mode searches by keyword."""
        index = self.index()
        if not index.chunks:
            return []
        depth = self.tuning.candidates
        rankings: list[list[int]] = []
        if mode != "vector" or self.embedder is None:
            rankings += [index.by_keyword(query, depth) for query in queries]
        if mode != "keyword" and self.embedder is not None:
            rankings += [index.by_vector(v, depth) for v in self.embedder.embed(queries)]
        passages = []
        for number, (position, score) in enumerate(fuse(rankings)[: k or self.tuning.top_k], 1):
            chunk = index.chunks[position]
            passages.append(
                Passage(
                    number=number,
                    document_id=chunk.document_id,
                    document=chunk.document,
                    title=chunk.title,
                    text=chunk.text,
                    start=chunk.start,
                    end=chunk.end,
                    score=round(score, 5),
                )
            )
        return passages

    # Questions

    def ask(self, question: str, model_id: str | None = None) -> Answer:
        model = self.model(model_id)
        started = time.perf_counter()
        state: dict[str, Any] = self._graph.invoke(
            {"question": question, "model": model, "attempts": 0, "usage": Usage()}
        )
        statements: list[Statement] = state.get("statements", [])
        return Answer(
            status="answered" if statements else "insufficient_evidence",
            answer=" ".join(s.text for s in statements) if statements else NO_ANSWER,
            statements=statements,
            passages=state["passages"],
            searches=state["searches"],
            removed_statements=len(state.get("problems", [])),
            model=model.id,
            usage=state["usage"],
            seconds=round(time.perf_counter() - started, 2),
        )

    def _build_graph(self) -> Any:
        graph = StateGraph(AskState)
        graph.add_node("plan", self._plan)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("write", self._write)
        graph.add_node("check", self._check)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_conditional_edges("retrieve", lambda s: "write" if s["passages"] else END)
        graph.add_edge("write", "check")
        graph.add_conditional_edges("check", self._after_check)
        return graph.compile()

    def _plan(self, state: AskState) -> AskState:
        planned, usage = state["model"].plan(state["question"])
        # Always search for the question itself too, in case the plan drops something.
        searches = list(dict.fromkeys([state["question"], *planned]))
        return {"searches": searches, "usage": state["usage"] + usage}

    def _retrieve(self, state: AskState) -> AskState:
        return {"passages": self.search(state["searches"], state["model"].max_passages)}

    def _write(self, state: AskState) -> AskState:
        feedback = "\n".join(state.get("problems", []))
        draft, usage = state["model"].draft(state["question"], state["passages"], feedback)
        return {
            "draft": draft,
            "attempts": state["attempts"] + 1,
            "usage": state["usage"] + usage,
        }

    def _check(self, state: AskState) -> AskState:
        draft = state["draft"]
        drafted = draft.statements if draft.answerable else []
        kept, problems = verify(drafted, state["passages"])
        earlier = state.get("statements", [])
        # Keep the first attempt if the second one came back with less.
        return {
            "statements": kept if len(kept) >= len(earlier) else earlier,
            "problems": problems,
        }

    def _after_check(self, state: AskState) -> str:
        return "write" if state["problems"] and state["attempts"] < MAX_ATTEMPTS else END
