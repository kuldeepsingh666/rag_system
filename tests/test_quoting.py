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


def test_whole_paragraphs_are_quoted(samples: RagService) -> None:
    best = samples.ask("Which firm led the Series B round?").statements[0]
    assert best.text.startswith("SAN FRANCISCO, CA - TechVenture Inc.")
    assert "led by Summit Partners" in best.text
    assert [citation.quote for citation in best.citations] == [best.text]


def test_a_heading_counts_but_is_not_an_answer(service: RagService) -> None:
    service.add_document(
        "prices.txt", b"Price list\n\nTeam plan:\n\n$15 a month per person\n\nEnd."
    )
    answer = service.ask("What is the price of the Team plan a month?")
    assert [statement.text for statement in answer.statements] == ["$15 a month per person"]


def test_a_number_further_up_the_page_says_which_document_is_meant(service: RagService) -> None:
    for number, total in ((4471, "$310"), (4472, "$905")):
        text = f"Halden Interiors\n\nInvoice INV-{number}\n\nOakland, CA\n\nTotal due: {total}"
        service.add_document(f"scan_{total[1:]}.txt", text.encode())
    answer = service.ask("What is the total due on invoice INV-4472?")
    assert [statement.text for statement in answer.statements] == ["Total due: $905"]
    assert service.ask("What is the total due on invoice INV-4479?").statements == []


def test_text_without_paragraphs_is_quoted_a_few_lines_at_a_time(service: RagService) -> None:
    """Most PDFs come out this way."""
    lines = [
        f"Item {number} is kept in warehouse {number + 700}, on a shelf." for number in range(60)
    ]
    service.add_document("stock.txt", "\n".join(["Stock list", *lines]).encode())
    answer = service.ask("Where is item 42 kept?")
    assert lines[42] in answer.statements[0].text
    assert all(len(statement.text) <= 350 for statement in answer.statements)
    assert len({statement.text for statement in answer.statements}) == len(answer.statements)


def test_long_numbers_are_not_cut_short(service: RagService) -> None:
    service.add_document("orders.txt", b"Orders\n\nWarehouse 100000 ships on Monday.")
    assert service.ask("When does warehouse 100000 ship?").status == "answered"
    assert service.ask("When does warehouse 100009 ship?").status == "insufficient_evidence"
