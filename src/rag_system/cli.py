"""Command line: rag ingest, ask, models, eval, reindex, setup-scans, serve."""

import argparse
import sys
import tempfile
from pathlib import Path

from pydantic import ValidationError

from rag_system.catalog import choose_embedder, describe
from rag_system.errors import RagError
from rag_system.evaluate import compare_search, load_questions, score_answers, search_by_kind
from rag_system.loading import SUPPORTED_TYPES
from rag_system.scans import set_up
from rag_system.service import RagService, match_vectors
from rag_system.settings import Settings
from rag_system.store import Store


def ingest(service: RagService, folder: Path) -> int:
    files = [folder] if folder.is_file() else sorted(folder.rglob("*"))
    files = [f for f in files if f.is_file() and f.suffix.lower() in SUPPORTED_TYPES]
    failed = 0
    for file in files:
        try:
            document, added = service.add_document(file.name, file.read_bytes())
            print(f"{'added' if added else 'unchanged':10} {document.name} ({document.chunks})")
            if document.unread_pages:
                pages = ", ".join(map(str, document.unread_pages))
                print(f"{'':10} no text could be read on page {pages}")
        except RagError as error:
            failed += 1
            print(f"{'skipped':10} {file.name}: {error}", file=sys.stderr)
    if not files:
        print(f"No {', '.join(sorted(SUPPORTED_TYPES))} files in {folder}.", file=sys.stderr)
    return 1 if failed or not files else 0


def ask(service: RagService, question: str, model: str | None) -> int:
    answer = service.ask(question, model)
    if not answer.statements:
        print(answer.answer)
    for statement in answer.statements:
        print(statement.text)
        for citation in statement.citations:
            quote = "" if citation.quote == statement.text else f': "{citation.quote}"'
            print(f"    {citation.document}{quote}")
    return 0


def list_models(service: RagService) -> int:
    for model_id in service.models:
        mark = "  default" if model_id == service.default_model else ""
        print(f"{model_id:32} {describe(model_id).name}{mark}")
    print(f"\nembedding model: {service.embedder.id if service.embedder else 'none'}")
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
        embedder = service.embedder.id if service.embedder else "none"
        print(f"{len(questions)} questions, {len(service.index().chunks)} passages, top {k}")
        print(f"embedding model: {embedder}\n")
        print(f"{'search':16}{'evidence found':>16}{'all found':>12}{'first hit':>12}")
        scores = compare_search(service, questions, k)
        for name, score in scores.items():
            print(f"{name:16}{score.recall:>16.1%}{score.complete:>12.1%}{score.first_hit:>12.2f}")
        best = "hybrid" if "hybrid" in scores else "keyword"
        print(f"\n{best}, by kind of question")
        for kind, found in search_by_kind(service, questions, k).items():
            print(f"{kind:16}{found:>16.1%}")

        if args.answers or args.model:
            heads = ("all facts", "declined", "removed", "seconds", "tokens")
            print(f"\n{'answers':32}" + "".join(f"{head:>11}" for head in heads))
            for model_id in args.model or [service.default_model]:
                got = score_answers(service, questions, model_id)
                print(
                    f"{model_id:32}{got.correct:>11.1%}{got.declined:>11.1%}"
                    f"{got.removed:>11}{got.seconds:>11.2f}{got.tokens:>11}"
                )
                print(f"  got wrong: {', '.join(got.wrong) or 'none'}")
    recall = scores[best].recall
    if recall < args.min_recall:
        print(f"\n{best} found {recall:.1%}, below {args.min_recall:.1%}.", file=sys.stderr)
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
    command.add_argument("--model", help="a model id from `rag models`")

    commands.add_parser("models", help="list the models you can use")

    command = commands.add_parser("eval", help="score search, and compare models")
    command.add_argument("--questions", type=Path, default=Path("evals/questions.jsonl"))
    command.add_argument("--documents", type=Path, default=Path("documents"))
    command.add_argument("--answers", action="store_true", help="also score the default model")
    command.add_argument("--model", action="append", help="score this model; repeat to compare")
    command.add_argument("--min-recall", type=float, default=0.0, help="fail below this (0 to 1)")

    commands.add_parser("reindex", help="index again after changing the embedding model")

    commands.add_parser("setup-scans", help="download what it takes to read scanned PDFs")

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
        if args.command == "setup-scans":
            set_up(settings.docling_models)
            print("Scanned PDFs can be read now.")
            return 0
        if args.command == "reindex":
            embedder = choose_embedder(settings.embedding_model, settings.access())
            count = match_vectors(Store(settings.database), embedder, rebuild=True)
            print(f"Indexed {count} passages again with {embedder.id if embedder else 'none'}.")
            return 0
        service = RagService.from_settings(settings)
        if args.command == "ingest":
            return ingest(service, args.path)
        if args.command == "models":
            return list_models(service)
        return ask(service, args.question, args.model)
    except ValidationError as error:
        for problem in error.errors():
            print(problem["msg"].removeprefix("Value error, "), file=sys.stderr)
    except RagError as error:
        print(error, file=sys.stderr)
    return 2
