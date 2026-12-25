import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from conftest import ROOT, LetterEmbedder, ScriptedModel, draft
from rag_system.errors import (
    DocumentNotFound,
    EmbeddingMismatch,
    UnknownModel,
    UnsupportedFileType,
)
from rag_system.models import Draft
from rag_system.quoting import QuotingModel
from rag_system.service import NO_ANSWER, RagService, match_vectors
from rag_system.store import Store

REPORT = b"Annual report\n\nRevenue was $45M in 2022.\n\nRevenue was $78M in 2023."
GOOD = ("Revenue was $45M in 2022.", 1, "Revenue was $45M in 2022")
FAKE = ("Revenue was $99M in 2022.", 1, "Revenue was $99M in 2022")
QUESTION = "What was revenue in 2022?"


def with_report(database: Path, *models: ScriptedModel) -> RagService:
    service = RagService(database, models)
    service.add_document("report.txt", REPORT)
    return service


@pytest.mark.usefixtures("either_graph")
class TestAnswers:
    def test_quotes_point_into_the_document(self, database: Path) -> None:
        service = with_report(database, ScriptedModel(draft(GOOD)))
        answer = service.ask(QUESTION)
        citation = answer.statements[0].citations[0]
        text = service.store.text(citation.document_id)
        assert answer.status == "answered"
        assert text[citation.start : citation.end] == citation.quote == "Revenue was $45M in 2022"

    def test_made_up_quote_is_sent_back_once_then_fixed(self, database: Path) -> None:
        model = ScriptedModel(draft(FAKE), draft(GOOD))
        answer = with_report(database, model).ask(QUESTION)
        assert answer.answer == GOOD[0]
        assert answer.removed_statements == 0
        assert model.feedback[0] == ""
        assert "$99M" in model.feedback[1]
        assert (answer.usage.input_tokens, answer.usage.output_tokens) == (210, 11)

    def test_made_up_answer_is_never_returned(self, database: Path) -> None:
        answer = with_report(database, ScriptedModel(draft(FAKE), draft(FAKE))).ask(QUESTION)
        assert answer.status == "insufficient_evidence"
        assert answer.answer == NO_ANSWER
        assert answer.statements == []
        assert answer.removed_statements == 1

    def test_good_statements_survive_a_worse_second_attempt(self, database: Path) -> None:
        model = ScriptedModel(draft(GOOD, FAKE), draft(FAKE))
        answer = with_report(database, model).ask(QUESTION)
        assert [statement.text for statement in answer.statements] == [GOOD[0]]

    def test_model_can_decline(self, database: Path) -> None:
        model = ScriptedModel(Draft(answerable=False, statements=[]))
        assert with_report(database, model).ask("Who won?").status == "insufficient_evidence"

    def test_plan_adds_to_the_question_and_never_replaces_it(self, database: Path) -> None:
        model = ScriptedModel(draft(GOOD), plan=["revenue 2022", "revenue 2023"])
        answer = with_report(database, model).ask("Compare revenue")
        assert answer.searches == ["Compare revenue", "revenue 2022", "revenue 2023"]

    def test_no_documents_means_nothing_is_drafted(self, database: Path) -> None:
        model = ScriptedModel()
        answer = RagService(database, [model]).ask("Anything here?")
        assert answer.status == "insufficient_evidence"
        assert model.feedback == []


def test_each_question_can_choose_its_model(database: Path) -> None:
    first = ScriptedModel(draft(GOOD), id="test/first")
    second = ScriptedModel(draft(GOOD), id="test/second")
    service = with_report(database, first, second)
    assert service.ask(QUESTION, "test/second").model == "test/second"
    assert service.ask(QUESTION).model == "test/first"
    with pytest.raises(UnknownModel, match="test/first, test/second"):
        service.ask(QUESTION, "test/third")


def test_same_file_twice_is_stored_once(service: RagService) -> None:
    first, added = service.add_document("report.txt", REPORT)
    again, added_again = service.add_document("report.txt", REPORT)
    assert (added, added_again) == (True, False)
    assert first == again
    assert len(service.store.documents()) == 1


def test_new_version_replaces_the_old_one(service: RagService) -> None:
    service.add_document("report.txt", REPORT)
    service.add_document("report.txt", b"Annual report\n\nRevenue was restated to $50M.")
    assert len(service.store.documents()) == 1
    assert "restated" in service.search(["revenue"])[0].text
    assert all("$45M" not in passage.text for passage in service.search(["revenue"]))


def test_deleted_document_can_no_longer_be_found(service: RagService) -> None:
    document, _ = service.add_document("report.txt", REPORT)
    assert service.search(["revenue"])
    service.delete_document(document.id)
    assert service.search(["revenue"]) == []
    with pytest.raises(DocumentNotFound):
        service.delete_document(document.id)


def test_refused_file_leaves_nothing_behind(service: RagService) -> None:
    with pytest.raises(UnsupportedFileType):
        service.add_document("tool.exe", b"MZ")
    assert service.store.documents() == []


def test_documents_survive_a_restart(service: RagService, database: Path) -> None:
    service.add_document("report.txt", REPORT)
    reopened = RagService(database, [QuotingModel()])
    assert reopened.search(["revenue"])[0].document == "report.txt"


def test_changes_by_another_process_are_picked_up(service: RagService, database: Path) -> None:
    other = RagService(database, [QuotingModel()])
    assert service.search(["revenue"]) == []
    other.add_document("report.txt", REPORT)
    assert service.search(["revenue"])


def test_embeddings_find_what_keywords_miss(database: Path) -> None:
    service = RagService(database, [QuotingModel()], LetterEmbedder())
    service.add_document("a.txt", b"zzz zzz zzz")
    service.add_document("b.txt", b"qqq qqq qqq")
    assert service.search(["qqqqqqqq"], mode="keyword") == []
    assert service.search(["qqqqqqqq"])[0].document == "b.txt"


def test_changing_the_embedding_model_needs_a_reindex(database: Path) -> None:
    service = RagService(database, [QuotingModel()], LetterEmbedder())
    service.add_document("report.txt", REPORT)
    with pytest.raises(EmbeddingMismatch, match="rag reindex"):
        RagService(database, [QuotingModel()])

    replacement = LetterEmbedder("test/other")
    assert match_vectors(Store(database), replacement, rebuild=True) == 1
    assert match_vectors(Store(database), replacement) == 0
    reopened = RagService(database, [QuotingModel()], replacement)
    assert reopened.search(["revenue"], mode="vector")[0].document == "report.txt"

    match_vectors(Store(database), None, rebuild=True)
    assert RagService(database, [QuotingModel()]).search(["revenue"])


def test_a_scan_is_read_again_once_that_is_possible(service: RagService) -> None:
    from test_loading import with_scan

    data = with_scan("Cover letter", "Kind regards")
    before, _ = service.add_document("letter.pdf", data)
    assert (before.scanned_pages, before.unread_pages) == ([], [2])
    assert service.add_document("letter.pdf", data) == (before, False)

    service.read_scans = lambda _data, _pages: {2: "The total due is $46,166.75"}
    after, added = service.add_document("letter.pdf", data)
    assert added
    assert (after.scanned_pages, after.unread_pages) == ([2], [])
    assert service.search(["total due"])[0].document == "letter.pdf"
    assert service.add_document("letter.pdf", data) == (after, False)


def test_a_database_from_an_earlier_version_still_opens(database: Path) -> None:
    with closing(sqlite3.connect(database)) as db:
        db.executescript((ROOT / "tests" / "version_1_2.sql").read_text())
    service = RagService(database, [QuotingModel()])
    old = service.store.documents()[0]
    assert (old.name, old.scanned_pages, old.unread_pages) == ("report.txt", [], [])
    assert service.search(["revenue"])
    service.add_document("notes.txt", b"Notes\n\nRevenue is up.")
    assert len(service.store.documents()) == 2
