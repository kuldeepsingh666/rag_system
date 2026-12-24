from collections.abc import Callable

import pytest

from conftest import ScriptedModel, draft
from rag_system.errors import DocumentNotFound, EmbeddingMismatch, UnsupportedFileType
from rag_system.models import Draft
from rag_system.providers import HashingEmbedder, QuotingModel
from rag_system.service import NO_ANSWER, RagService
from rag_system.settings import Settings

REPORT = b"Annual report\n\nRevenue was $45M in 2022.\n\nRevenue was $78M in 2023."
Make = Callable[..., Settings]


def scripted(make_settings: Make, *drafts: Draft, plan: list[str] | None = None) -> RagService:
    service = RagService(make_settings(), HashingEmbedder(), ScriptedModel(*drafts, plan=plan))
    service.add_document("report.txt", REPORT)
    return service


GOOD = ("Revenue was $45M in 2022.", 1, "Revenue was $45M in 2022")
FAKE = ("Revenue was $99M in 2022.", 1, "Revenue was $99M in 2022")


def test_answer_carries_quotes_that_point_into_the_document(make_settings: Make) -> None:
    service = scripted(make_settings, draft(GOOD))
    answer = service.ask("What was revenue in 2022?")
    citation = answer.statements[0].citations[0]
    text = service.store.text(citation.document_id)
    assert answer.status == "answered"
    assert text[citation.start : citation.end] == citation.quote == "Revenue was $45M in 2022"


def test_made_up_quote_is_sent_back_once_then_fixed(make_settings: Make) -> None:
    service = scripted(make_settings, draft(FAKE), draft(GOOD))
    answer = service.ask("What was revenue in 2022?")
    assert answer.answer == GOOD[0]
    assert answer.removed_statements == 0
    assert service.model.feedback[0] == ""
    assert "$99M" in service.model.feedback[1]


def test_made_up_answer_is_never_returned(make_settings: Make) -> None:
    service = scripted(make_settings, draft(FAKE), draft(FAKE))
    answer = service.ask("What was revenue in 2022?")
    assert answer.status == "insufficient_evidence"
    assert answer.answer == NO_ANSWER
    assert answer.statements == []
    assert answer.removed_statements == 1


def test_good_statements_survive_a_worse_second_attempt(make_settings: Make) -> None:
    service = scripted(make_settings, draft(GOOD, FAKE), draft(FAKE))
    answer = service.ask("What was revenue in 2022?")
    assert [statement.text for statement in answer.statements] == [GOOD[0]]


def test_model_can_decline(make_settings: Make) -> None:
    service = scripted(make_settings, Draft(answerable=False, statements=[]))
    assert service.ask("Who is the CEO?").status == "insufficient_evidence"


def test_plan_adds_to_the_question_and_never_replaces_it(make_settings: Make) -> None:
    service = scripted(make_settings, draft(GOOD), plan=["revenue 2022", "revenue 2023"])
    answer = service.ask("Compare revenue")
    assert answer.searches == ["Compare revenue", "revenue 2022", "revenue 2023"]


def test_no_documents_means_no_model_call(make_settings: Make) -> None:
    service = RagService(make_settings(), HashingEmbedder(), ScriptedModel())
    assert service.ask("Anything here?").status == "insufficient_evidence"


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


def test_documents_survive_a_restart(service: RagService, make_settings: Make) -> None:
    service.add_document("report.txt", REPORT)
    reopened = RagService(make_settings(), HashingEmbedder(), QuotingModel())
    assert reopened.search(["revenue"])[0].document == "report.txt"


def test_changes_by_another_process_are_picked_up(service: RagService, make_settings: Make) -> None:
    other = RagService(make_settings(), HashingEmbedder(), QuotingModel())
    assert service.search(["revenue"]) == []
    other.add_document("report.txt", REPORT)
    assert service.search(["revenue"])


def test_vectors_from_another_model_are_refused(service: RagService, make_settings: Make) -> None:
    class Other(HashingEmbedder):
        name = "something-else"

    with pytest.raises(EmbeddingMismatch, match="ingest the documents again"):
        RagService(make_settings(), Other(), QuotingModel())
