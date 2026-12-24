"""Answers without an AI model, on the sample documents."""

import pytest

from conftest import ROOT
from rag_system.quoting import QuotingModel
from rag_system.service import RagService


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory) -> RagService:
    service = RagService(tmp_path_factory.mktemp("samples") / "rag.db", [QuotingModel()])
    for file in (ROOT / "documents").glob("*.txt"):
        service.add_document(file.name, file.read_bytes())
    return service


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of France?",
        "What is the population of Germany?",
        "Who is the mayor of London?",
        "How do I install Kubernetes?",
        "What is the meaning of life?",
        "Tell me a joke",
    ],
)
def test_unrelated_questions_are_turned_down(samples: RagService, question: str) -> None:
    """The documents have a word or two of each of these, but no answer to any of them."""
    answer = samples.ask(question)
    assert answer.status == "insufficient_evidence"
    assert answer.statements == []


@pytest.mark.parametrize(
    ("question", "quote"),
    [
        ("Who founded DataSync Solutions?", "Robert Kim"),  # the documents say "co-founded"
        ("Is ProjectFlow SOC 2 certified?", "SOC 2 Type II"),  # the file name has the product
        ("How much parental leave do employees get?", "16 weeks"),
        ("Who is the head of UK sales?", "Emily Watson"),
    ],
)
def test_real_questions_are_still_answered(samples: RagService, question: str, quote: str) -> None:
    answer = samples.ask(question)
    assert answer.status == "answered"
    assert quote in answer.answer


def test_long_numbers_are_not_cut_short(service: RagService) -> None:
    service.add_document("orders.txt", b"Orders\n\nWarehouse 100000 ships on Monday.")
    assert service.ask("When does warehouse 100000 ship?").status == "answered"
    assert service.ask("When does warehouse 100009 ship?").status == "insufficient_evidence"
