"""Use the built demo in a real browser, the way a visitor would.

    python3 scripts/build_demo.py
    uv run --with playwright python demo/check.py [folder for screenshots]

It needs Google Chrome. No AI provider is called: the script answers in their place.
"""

import functools
import http.server
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Page, Route, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from test_loading import make_pdf  # noqa: E402

LEAD = "Lead Investor: Summit Partners"
DRAFT = {
    "answerable": True,
    "statements": [
        {"text": "Summit Partners led it.", "citations": [{"passage": 1, "quote": LEAD}]},
        {"text": "It raised $900 million.", "citations": [{"passage": 1, "quote": LEAD}]},
    ],
}


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_: object) -> None:
        pass


class Providers:
    """Answers requests meant for OpenAI, Anthropic and Google."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.refuse_next = False

    def __call__(self, route: Route) -> None:
        cors = {"access-control-allow-origin": "*", "access-control-allow-headers": "*"}
        if route.request.method == "OPTIONS":
            return route.fulfill(status=204, headers=cors)
        body = route.request.post_data_json
        self.seen.append((route.request.url, route.request.headers, body))
        if self.refuse_next:
            self.refuse_next = False
            return route.fulfill(status=401, headers=cors, body="{}")
        claude = "anthropic" in route.request.url
        schema = body["output_config"]["format"] if claude else body["response_format"]
        shape = schema["schema"] if claude else schema["json_schema"]["schema"]
        if "searches" in shape["properties"]:
            found: dict[str, Any] = {"searches": ["Series B lead investor"]}
        else:
            passages = json.loads(body["messages"][-1]["content"])["passages"]
            number = next(p["passage"] for p in passages if LEAD in p["text"])
            for statement in DRAFT["statements"]:  # type: ignore[attr-defined]
                statement["citations"][0]["passage"] = number
            found = DRAFT
        text = json.dumps(found)
        reply = (
            {"content": [{"type": "text", "text": text}], "usage": {"input_tokens": 900}}
            if claude
            else {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 900}}
        )
        return route.fulfill(status=200, headers=cors, json=reply)


def ask(page: Page, question: str) -> None:
    page.fill("#question", question)
    page.press("#question", "Enter")


def check_visit(browser: Browser, address: str, phone: bool) -> None:
    size = {"width": 390, "height": 844} if phone else {"width": 1280, "height": 900}
    context = browser.new_context(viewport=size, color_scheme="dark" if phone else "light")
    providers = Providers()
    for host in ("api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com"):
        context.route(f"https://{host}/**", providers)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

    began = time.perf_counter()
    page.goto(address)
    page.wait_for_selector("#examples button", timeout=60_000)
    print(f"  ready in {time.perf_counter() - began:.1f} s")
    assert page.locator("#documents li").count() == 18

    # Quotes only: answer, highlight the source, and decline.
    page.click("#examples button >> nth=0")
    page.wait_for_selector("#statements li")
    assert "Summit Partners" in page.inner_text("#statements")
    assert "may not answer it" in page.inner_text("#status")
    page.click(".quote >> nth=0")
    page.wait_for_selector("#source-text mark")
    assert page.inner_text("#source-text mark") == page.inner_text(".quote mark >> nth=0")
    if len(sys.argv) > 1:
        page.evaluate("scrollTo(0, 0)")
        page.screenshot(path=str(Path(sys.argv[1]) / f"{'phone' if phone else 'desktop'}.png"))
    for question in ("What was TechVenture's Q4 2025 revenue?", "What is the capital of France?"):
        ask(page, question)
        page.wait_for_selector("#status:has-text('closely enough')")
        assert page.locator("#statements li").count() == 0

    # Documents: text, PDF, and a file that can't be read.
    for name, data in {
        "notes.txt": "Team notes 😀\n\nThe mascot is called Ziggy and lives in Pune.".encode(),
        "memo.pdf": make_pdf("The mascot Quokka moved to Nagpur"),
    }.items():
        page.set_input_files("#file", {"name": name, "mimeType": "x/y", "buffer": data})
        page.click("#upload button")
        page.wait_for_selector(f"#upload-status:has-text('Added {name}')", timeout=20_000)
    page.set_input_files("#file", {"name": "bad.pdf", "mimeType": "x/y", "buffer": b"nope"})
    page.click("#upload button")
    page.wait_for_selector("#upload-status:has-text('damaged')")
    for question, expected in (
        ("Where does the mascot Ziggy live?", "Pune"),
        ("Where did the mascot Quokka move?", "Nagpur"),
    ):
        ask(page, question)
        page.wait_for_selector(f"#statements:has-text('{expected}')")

    # AI models: ask for a key, cope with a refusal, answer, and drop the false statement.
    question = "Which firm led the Series B round?"
    page.select_option("#model", "openai/gpt-6-luna")
    ask(page, question)
    page.wait_for_selector("#key-dialog[open]")
    page.click("#key-dialog .plain")
    page.wait_for_selector("#status:has-text('your own OpenAI API key')")
    for model, header, host in (
        ("openai/gpt-6-luna", "authorization", "api.openai.com"),
        ("anthropic/claude-haiku-5-5", "x-api-key", "api.anthropic.com"),
        ("google/gemini-helium", "authorization", "generativelanguage.googleapis.com"),
    ):
        providers.seen.clear()
        providers.refuse_next = True
        page.select_option("#model", model)
        ask(page, question)
        page.wait_for_selector("#key-dialog[open]")
        page.fill("#key", "wrong")
        page.click("#key-dialog button >> nth=0")
        page.wait_for_selector('#key-label:has-text("didn\'t accept")')
        page.fill("#key", "right")
        page.click("#key-dialog button >> nth=0")
        page.wait_for_selector("#about:has-text('tokens')")
        assert "Summit Partners led it." in page.inner_text("#statements")
        assert "$900" not in page.inner_text("#statements")
        assert "1 statement was left out" in page.inner_text("#about")
        assert all(url.startswith(f"https://{host}/") for url, _, _ in providers.seen)
        assert providers.seen[-1][1][header].endswith("right")
        if host == "api.anthropic.com":
            assert providers.seen[-1][1]["anthropic-dangerous-direct-browser-access"] == "true"
    errors = [error for error in errors if "401" not in error]  # the refusals above
    assert errors == [], errors[:3]

    # A key typed here can't go anywhere else, from the page or from the worker.
    for place in (page, page.workers[0]):
        tried = place.evaluate("fetch('https://example.com').then(() => 'sent', () => 'blocked')")
        assert tried == "blocked", place
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    context.close()


def main() -> None:
    handler = functools.partial(Quiet, directory=str(ROOT / "site"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for phone in (False, True):
            print("phone" if phone else "desktop")
            check_visit(browser, f"http://127.0.0.1:{server.server_port}/", phone)
        browser.close()
    print("The demo works.")


if __name__ == "__main__":
    main()
