"""Command line: rag ingest, rag ask, rag eval, rag serve."""

import argparse
import sys
import tempfile
from pathlib import Path

from pydantic import ValidationError

from rag_system.errors import RagError
from rag_system.evaluate import compare_search, load_questions, score_answers, search_by_kind
from rag_system.loading import SUPPORTED_TYPES
from rag_system.service import RagService
from rag_system.settings import Settings


def ingest(service: RagService, folder: Path) -> int:
    files = [folder] if folder.is_file() else sorted(folder.rglob("*"))
    files = [f for f in files if f.is_file() and f.suffix.lower() in SUPPORTED_TYPES]
    failed = 0
    for file in files:
        try:
            document, added = service.add_document(file.name, file.read_bytes())
            print(f"{'added' if added else 'unchanged':10} {document.name} ({document.chunks})")
        except RagError as error:
            failed += 1
            print(f"{'skipped':10} {file.name}: {error}", file=sys.stderr)
    if not files:
        print(f"No {', '.join(sorted(SUPPORTED_TYPES))} files in {folder}.", file=sys.stderr)
    return 1 if failed or not files else 0


def ask(service: RagService, question: str) -> int:
    answer = service.ask(question)
    if not answer.statements:
        print(answer.answer)
    for statement in answer.statements:
        print(statement.text)
        for citation in statement.citations:
            print(f'    {citation.document}: "{citation.quote}"')
    return 0


def evaluate(settings: Settings, args: argparse.Namespace) -> int:
    questions = load_questions(args.questions)
    with tempfile.TemporaryDirectory() as folder:
        fresh = settings.model_copy(update={"database": Path(folder) / "eval.db"})
        service = RagService.from_settings(fresh)
        for file in sorted(args.documents.glob("*")):
            if file.suffix.lower() in SUPPORTED_TYPES:
                service.add_document(file.name, file.read_bytes())

        k = settings.top_k
        print(f"{len(questions)} questions, {len(service.index().chunks)} passages, top {k}")
        print(f"embeddings: {service.embedder.name}, answers: {service.model.name}\n")
        print(f"{'search':16}{'evidence found':>16}{'all found':>12}{'first hit':>12}")
        scores = compare_search(service, questions, k)
        for name, score in scores.items():
            print(f"{name:16}{score.recall:>16.1%}{score.complete:>12.1%}{score.first_hit:>12.2f}")
        print("\nhybrid, by kind of question")
        for kind, recall in search_by_kind(service, questions, k).items():
            print(f"{kind:16}{recall:>16.1%}")
        if args.answers:
            answers = score_answers(service, questions)
            print(f"\nanswers with every expected fact   {answers.correct:.1%}")
            print(f"unanswerable questions declined    {answers.declined:.1%}")
            print(f"got wrong: {', '.join(answers.wrong) or 'none'}")
    recall = scores["hybrid"].recall
    if recall < args.min_recall:
        print(f"\nHybrid recall {recall:.1%} is below {args.min_recall:.1%}.", file=sys.stderr)
        return 1
    return 0


def serve(settings: Settings, host: str, port: int) -> int:
    import uvicorn

    from rag_system.api import create_app

    uvicorn.run(create_app(settings), host=host, port=port, log_config=None, access_log=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("ingest", help="add a file or folder of documents")
    command.add_argument("path", type=Path)

    command = commands.add_parser("ask", help="ask a question")
    command.add_argument("question")

    command = commands.add_parser("eval", help="score search and answers")
    command.add_argument("--questions", type=Path, default=Path("evals/questions.jsonl"))
    command.add_argument("--documents", type=Path, default=Path("documents"))
    command.add_argument("--answers", action="store_true", help="also score written answers")
    command.add_argument("--min-recall", type=float, default=0.0, help="fail below this (0 to 1)")

    command = commands.add_parser("serve", help="run the API and web page")
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    try:
        settings = Settings()
        if args.command == "serve":
            return serve(settings, args.host, args.port)
        if args.command == "eval":
            return evaluate(settings, args)
        service = RagService.from_settings(settings)
        if args.command == "ingest":
            return ingest(service, args.path)
        return ask(service, args.question)
    except ValidationError as error:
        for problem in error.errors():
            print(problem["msg"].removeprefix("Value error, "), file=sys.stderr)
    except RagError as error:
        print(error, file=sys.stderr)
    return 2
