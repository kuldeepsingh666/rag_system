from collections.abc import Callable
from pathlib import Path

import pytest

from rag_system.models import Draft, DraftCitation, DraftStatement, Passage
from rag_system.providers import HashingEmbedder, QuotingModel
from rag_system.service import RagService
from rag_system.settings import Settings

ROOT = Path(__file__).parent.parent


@pytest.fixture
def make_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Settings]:
    for name in ("OPENAI_API_KEY", "RAG_PROVIDER", "RAG_API_KEYS", "RAG_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)

    def make(**changes: object) -> Settings:
        values = {
            "provider": "offline",
            "environment": "development",
            "database": tmp_path / "rag.db",
            **changes,
        }
        return Settings(_env_file=None, **values)

    return make


@pytest.fixture
def service(make_settings: Callable[..., Settings]) -> RagService:
    return RagService(make_settings(), HashingEmbedder(), QuotingModel())


class ScriptedModel:
    """Returns prepared drafts in order and records what it was asked."""

    name = "scripted"

    def __init__(self, *drafts: Draft, plan: list[str] | None = None) -> None:
        self.drafts = list(drafts)
        self.searches = plan or []
        self.feedback: list[str] = []

    def plan(self, question: str) -> list[str]:
        return self.searches

    def draft(self, question: str, passages: list[Passage], feedback: str = "") -> Draft:
        self.feedback.append(feedback)
        return self.drafts.pop(0)


def draft(*statements: tuple[str, int, str]) -> Draft:
    return Draft(
        answerable=True,
        statements=[
            DraftStatement(text=text, citations=[DraftCitation(passage=number, quote=quote)])
            for text, number, quote in statements
        ],
    )
