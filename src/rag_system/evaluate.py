"""Measure search and answers against a file of questions with known evidence.

Each question lists the exact text that has to be found, so scoring is a string check
rather than an opinion. Run it with `rag eval`.
"""

from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import fmean

from pydantic import BaseModel, TypeAdapter

from rag_system.models import Passage
from rag_system.service import RagService, SearchMode


class Evidence(BaseModel):
    document: str
    text: str


class Question(BaseModel):
    id: str
    kind: str
    question: str
    evidence: list[list[Evidence]]  # every inner list needs one match
    answer_includes: list[list[str]]  # likewise, matched against the written answer


class SearchScore(BaseModel):
    recall: float  # share of the evidence found in the top k
    complete: float  # share of questions with all of their evidence found
    first_hit: float  # mean reciprocal rank of the first useful passage


class AnswerScore(BaseModel):
    correct: float  # answerable questions whose answer has every expected fact
    declined: float  # unanswerable questions that were turned down
    removed: int  # statements that failed a check and were left out
    seconds: float  # average time for one question
    tokens: int  # average tokens for one question, input and output
    wrong: list[str]


def load_questions(path: Path) -> list[Question]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return TypeAdapter(list[Question]).validate_json(f"[{','.join(lines)}]")


def _supplies(passage: Passage, need: list[Evidence]) -> bool:
    return any(e.document == passage.document and e.text in passage.text for e in need)


def score_search(questions: list[Question], search: Callable[[str], list[Passage]]) -> SearchScore:
    recalls, ranks = [], []
    for question in questions:
        if not question.evidence:
            continue
        passages = search(question.question)
        found = [any(_supplies(p, need) for p in passages) for need in question.evidence]
        useful = [any(_supplies(p, need) for need in question.evidence) for p in passages]
        recalls.append(fmean(found))
        ranks.append(1 / (useful.index(True) + 1) if any(useful) else 0.0)
    return SearchScore(
        recall=fmean(recalls), complete=fmean(r == 1 for r in recalls), first_hit=fmean(ranks)
    )


def compare_search(
    service: RagService, questions: list[Question], k: int
) -> dict[str, SearchScore]:
    """Score each kind of search the service can do, and the best one with planning."""
    modes: tuple[SearchMode, ...] = ("keyword", "vector", "hybrid")
    if service.embedder is None:
        modes = ("keyword",)
    scores: dict[str, SearchScore] = {}
    for mode in modes:
        scores[mode] = score_search(questions, partial(_search_once, service, k, mode))
    plan = service.model(None).plan
    scores[f"{modes[-1]} + plan"] = score_search(
        questions, lambda q: service.search([q, *plan(q)[0]], k)
    )
    return scores


def _search_once(service: RagService, k: int, mode: SearchMode, question: str) -> list[Passage]:
    return service.search([question], k, mode)


def search_by_kind(service: RagService, questions: list[Question], k: int) -> dict[str, float]:
    groups: dict[str, list[Question]] = defaultdict(list)
    for question in questions:
        if question.evidence:
            groups[question.kind].append(question)
    return {
        kind: score_search(group, lambda q: service.search([q], k)).recall
        for kind, group in groups.items()
    }


def score_answers(
    service: RagService, questions: list[Question], model_id: str | None = None
) -> AnswerScore:
    correct, declined, wrong, answers = [], [], [], []
    for question in questions:
        answer = service.ask(question.question, model_id)
        answers.append(answer)
        if question.evidence:
            text = answer.answer.casefold()
            good = answer.status == "answered" and all(
                any(option.casefold() in text for option in fact)
                for fact in question.answer_includes
            )
            correct.append(good)
        else:
            good = answer.status == "insufficient_evidence"
            declined.append(good)
        if not good:
            wrong.append(question.id)
    return AnswerScore(
        correct=fmean(correct),
        declined=fmean(declined),
        removed=sum(answer.removed_statements for answer in answers),
        seconds=fmean(answer.seconds for answer in answers),
        tokens=round(fmean(a.usage.input_tokens + a.usage.output_tokens for a in answers)),
        wrong=wrong,
    )
