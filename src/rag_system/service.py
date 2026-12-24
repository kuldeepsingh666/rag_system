"""The application itself: add documents, search them, answer questions."""

import hashlib
import logging
import threading
from collections.abc import Sequence
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from rag_system.chunking import split_text
from rag_system.errors import UnreadableDocument
from rag_system.loading import clean_name, read_text, title_of
from rag_system.metrics import ANSWERS, REMOVED
from rag_system.models import Answer, Document, Draft, Passage, Statement
from rag_system.providers import Embedder, LanguageModel, build_providers
from rag_system.search import SearchIndex, fuse
from rag_system.settings import Settings
from rag_system.store import Store
from rag_system.verify import verify

log = logging.getLogger(__name__)

SearchMode = Literal["hybrid", "keyword", "vector"]
MAX_ATTEMPTS = 2
NO_ANSWER = "The documents don't contain enough information to answer this."


class AskState(TypedDict, total=False):
    question: str
    searches: list[str]
    passages: list[Passage]
    draft: Draft
    statements: list[Statement]
    problems: list[str]
    attempts: int


class RagService:
    def __init__(self, settings: Settings, embedder: Embedder, model: LanguageModel) -> None:
        self.settings = settings
        self.embedder = embedder
        self.model = model
        self.store = Store(settings.database, embedder.name, embedder.dimensions)
        self._loading = threading.Lock()
        self._index = SearchIndex(*self.store.load())
        self._graph = self._build_graph()

    @classmethod
    def from_settings(cls, settings: Settings) -> "RagService":
        return cls(settings, *build_providers(settings))

    # Documents

    def add_document(self, name: str, data: bytes) -> tuple[Document, bool]:
        """Add a file. Returns the document, and False if it was already there unchanged."""
        name = clean_name(name)
        if not name:
            raise UnreadableDocument("The file needs a name.")
        document_id = hashlib.sha256(name.encode() + b"\0" + data).hexdigest()[:16]
        if self.store.has(document_id, name):
            return self.store.document(document_id), False
        text = read_text(name, data)
        title = title_of(text)
        spans = split_text(text, self.settings.chunk_chars, self.settings.chunk_overlap_chars)
        # The title goes with each passage, so "Pricing" is found as "InsightEngine pricing".
        vectors = self.embedder.embed([f"{title}\n{text[s.start : s.end]}" for s in spans])
        self.store.save(document_id, name, title, text, spans, vectors)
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
        index = self.index()
        if not index.chunks:
            return []
        depth = self.settings.candidates
        rankings: list[list[int]] = []
        if mode != "vector":
            rankings += [index.by_keyword(query, depth) for query in queries]
        if mode != "keyword":
            rankings += [index.by_vector(v, depth) for v in self.embedder.embed(queries)]
        passages = []
        for number, (position, score) in enumerate(fuse(rankings)[: k or self.settings.top_k], 1):
            chunk = index.chunks[position]
            passages.append(
                Passage(
                    number=number,
                    document_id=chunk.document_id,
                    document=chunk.document,
                    text=chunk.text,
                    start=chunk.start,
                    end=chunk.end,
                    score=round(score, 5),
                )
            )
        return passages

    # Questions

    def ask(self, question: str) -> Answer:
        state: dict[str, Any] = self._graph.invoke({"question": question, "attempts": 0})
        statements: list[Statement] = state.get("statements", [])
        removed = len(state.get("problems", []))
        answer = Answer(
            status="answered" if statements else "insufficient_evidence",
            answer=" ".join(s.text for s in statements) if statements else NO_ANSWER,
            statements=statements,
            passages=state["passages"],
            searches=state["searches"],
            removed_statements=removed,
            model=self.model.name,
        )
        ANSWERS.labels(answer.status).inc()
        REMOVED.inc(removed)
        return answer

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
        # Always search for the question itself too, in case the plan drops something.
        searches = [state["question"], *self.model.plan(state["question"])]
        return {"searches": list(dict.fromkeys(searches))}

    def _retrieve(self, state: AskState) -> AskState:
        return {"passages": self.search(state["searches"])}

    def _write(self, state: AskState) -> AskState:
        feedback = "\n".join(state.get("problems", []))
        draft = self.model.draft(state["question"], state["passages"], feedback)
        return {"draft": draft, "attempts": state["attempts"] + 1}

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
