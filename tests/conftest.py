from array import array
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from rag_system.embeddings import Vector, unit
from rag_system.graph import SmallGraph
from rag_system.models import Draft, DraftCitation, DraftStatement, Passage, Usage
from rag_system.quoting import QuotingModel
from rag_system.service import RagService
from rag_system.settings import Settings

ROOT = Path(__file__).parent.parent
VARIABLES = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "RAG_CHAT_MODELS")
VARIABLES += ("RAG_API_KEYS", "RAG_ENVIRONMENT", "RAG_EMBEDDING_MODEL", "RAG_CUSTOM_URL")


@pytest.fixture
def make_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Settings]:
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)

    def make(**changes: object) -> Settings:
        values = {"environment": "development", "database": tmp_path / "rag.db", **changes}
        return Settings(_env_file=None, **values)

    return make


@pytest.fixture(params=["langgraph", "small graph"])
def either_graph(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a test on LangGraph, which the server uses, and on the browser's stand-in."""
    if request.param == "small graph":
        monkeypatch.setattr("rag_system.service.StateGraph", SmallGraph)


@pytest.fixture
def database(tmp_path: Path) -> Path:
    return tmp_path / "rag.db"


@pytest.fixture
def service(database: Path) -> RagService:
    return RagService(database, [QuotingModel()])


class LetterEmbedder:
    """A stand-in for an embedding model: texts are close if they use the same letters."""

    def __init__(self, id: str = "test/letters") -> None:
        self.id = id
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        self.calls += 1
        letters = "abcdefghijklmnopqrstuvwxyz0123456789"
        return [unit([text.lower().count(letter) + 0.01 for letter in letters]) for text in texts]


class ScriptedModel:
    """Returns prepared drafts in order and records what it was asked."""

    label = "Scripted"
    max_passages = None

    def __init__(self, *drafts: Draft, plan: Sequence[str] = (), id: str = "test/scripted") -> None:
        self.id = id
        self.drafts = list(drafts)
        self.searches = list(plan)
        self.feedback: list[str] = []

    def plan(self, question: str) -> tuple[list[str], Usage]:
        return self.searches, Usage(input_tokens=10, output_tokens=1)

    def draft(
        self, question: str, passages: list[Passage], feedback: str = ""
    ) -> tuple[Draft, Usage]:
        self.feedback.append(feedback)
        return self.drafts.pop(0), Usage(input_tokens=100, output_tokens=5)


def draft(*statements: tuple[str, int, str]) -> Draft:
    return Draft(
        answerable=True,
        statements=[
            DraftStatement(text=text, citations=[DraftCitation(passage=number, quote=quote)])
            for text, number, quote in statements
        ],
    )


def vector(*values: float) -> Vector:
    return array("f", values)
