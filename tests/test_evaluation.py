from collections.abc import Callable
from pathlib import Path

import pytest

from conftest import ROOT, LetterEmbedder
from rag_system.cli import main
from rag_system.evaluate import compare_search, load_questions
from rag_system.quoting import QuotingModel
from rag_system.service import RagService
from rag_system.settings import Settings

QUESTIONS = load_questions(ROOT / "evals" / "questions.jsonl")
DOCUMENTS = ROOT / "documents"


def test_question_ids_are_unique() -> None:
    assert len({question.id for question in QUESTIONS}) == len(QUESTIONS)


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda question: question.id)
def test_expected_evidence_is_really_in_the_documents(question) -> None:  # type: ignore[no-untyped-def]
    """Stops the evaluation from marking a right answer wrong."""
    assert bool(question.evidence) == (question.kind != "unanswerable")
    assert bool(question.answer_includes) == bool(question.evidence)
    for need in question.evidence:
        for evidence in need:
            text = (DOCUMENTS / evidence.document).read_text(encoding="utf-8")
            assert evidence.text in text


def test_every_evidence_line_fits_inside_some_passage(service: RagService) -> None:
    for file in DOCUMENTS.glob("*.txt"):
        service.add_document(file.name, file.read_bytes())
    chunks = service.index().chunks
    for question in QUESTIONS:
        for need in question.evidence:
            assert any(e.document == c.document and e.text in c.text for e in need for c in chunks)
    scores = compare_search(service, QUESTIONS, 6)
    assert list(scores) == ["keyword", "keyword + plan"]
    assert scores["keyword"].recall >= 0.85


def test_every_kind_of_search_is_scored_when_there_are_embeddings(database: Path) -> None:
    service = RagService(database, [QuotingModel()], LetterEmbedder())
    service.add_document("doc_01.txt", (DOCUMENTS / "doc_01_techventure_overview.txt").read_bytes())
    scores = compare_search(service, QUESTIONS[:3], 6)
    assert list(scores) == ["keyword", "vector", "hybrid", "hybrid + plan"]


def test_command_line(
    make_settings: Callable[..., Settings],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("rag_system.cli.Settings", make_settings)
    assert main(["ingest", str(DOCUMENTS)]) == 0
    assert main(["ask", "Which firm led the Series B round?"]) == 0
    assert capsys.readouterr().out.count("led by Summit Partners") == 1
    folders = ["--documents", str(DOCUMENTS), "--questions", str(ROOT / "evals/questions.jsonl")]
    assert main(["eval", "--min-recall", "0.85", "--model", "offline/quoting", *folders]) == 0
    assert "all facts" in capsys.readouterr().out
    assert main(["eval", "--min-recall", "1", *folders]) == 1
    assert main(["models"]) == 0
    assert "offline/quoting" in capsys.readouterr().out
    assert main(["ask", "Anything?", "--model", "openai/none"]) == 2
    assert "Choose from: offline/quoting" in capsys.readouterr().err
    assert main(["reindex"]) == 0
    assert main(["ingest", str(tmp_path / "nothing")]) == 1


def test_missing_model_is_explained(
    make_settings: Callable[..., Settings],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("rag_system.cli.Settings", lambda: make_settings(environment="production"))
    assert main(["ask", "Anything?"]) == 2
    assert "RAG_CHAT_MODELS=offline/quoting" in capsys.readouterr().err
