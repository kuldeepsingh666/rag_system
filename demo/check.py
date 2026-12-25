"""Use the built demo in a real browser, the way a visitor would.

    python3 scripts/build_demo.py
    uv run --group browser python demo/check.py [folder for screenshots]

It needs Google Chrome. No AI provider is called: the script answers in their place.
"""

import functools
import http.server
import io
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Page, Route, sync_playwright
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from test_loading import SCAN, make_pdf, with_scan  # noqa: E402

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


def sideways(data: bytes) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    writer.pages[0].rotate(90)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def ask(page: Page, question: str, expected: str) -> str:
    """Ask, wait until the answer has some text in it, and return all of it."""
    page.fill("#question", question)
    page.press("#question", "Enter")
    page.wait_for_selector(f".turn:last-child:has-text({json.dumps(expected)})", timeout=20_000)
    return page.inner_text(".turn:last-child")


def upload(page: Page, name: str, data: bytes) -> str:
    """Add a file and return what the page says about it."""
    page.set_input_files("#file", {"name": name, "mimeType": "x/y", "buffer": data})
    page.wait_for_selector(f"#upload-status:text-matches('{name}(?!.*…)')", timeout=60_000)
    return page.inner_text("#upload-status")


def check_quotes(page: Page, phone: bool) -> None:
    page.click("#examples button >> nth=0")
    page.wait_for_selector(".quote")
    assert "Summit Partners" in page.inner_text(".quote >> nth=0")
    assert "may not answer it" in page.inner_text(".turn")
    top, box = page.locator(".quote >> nth=0").bounding_box(), page.locator("#ask").bounding_box()
    assert top and box and top["y"] + 100 < box["y"], "the answer is out of sight"
    page.click(".quote >> nth=0")
    page.wait_for_selector("#source-text mark")
    shown = " ".join(page.inner_text("#source-text mark").split())
    assert shown == " ".join(page.inner_text(".quote blockquote >> nth=0").split())
    if len(sys.argv) > 1:
        page.wait_for_timeout(500)
        page.screenshot(path=str(Path(sys.argv[1]) / f"{'phone' if phone else 'desktop'}.png"))
    if phone:
        page.click("#panel .close")
    ask(page, "Who approved the board minutes?", "David Park, Board Secretary")
    if phone:
        page.click(".turn:last-child .quote:has-text('Board Secretary')")
    page.wait_for_selector("#source-text mark:has-text('Board Secretary')")
    mark, text = (page.locator(f"#source-text{end}").bounding_box() for end in (" mark", ""))
    assert mark and text and text["y"] < mark["y"] < text["y"] + text["height"] - 20, "out of view"
    if phone:
        page.click("#panel .close")
    for question in ("What was TechVenture's Q4 2025 revenue?", "What is the capital of France?"):
        ask(page, question, "closely enough")
        assert page.locator(".turn:last-child .quote").count() == 0


def check_documents(page: Page) -> None:
    notes = "Team notes 😀\n\nThe mascot is called Ziggy and lives in Pune."
    assert upload(page, "notes.txt", notes.encode()) == "Added notes.txt."
    assert upload(page, "notes.txt", notes.encode()) == "notes.txt was already here."
    assert (
        upload(page, "memo.pdf", make_pdf("The mascot Quokka moved to Nagpur")) == "Added memo.pdf."
    )
    assert "damaged" in upload(page, "bad.pdf", b"nope")
    ask(page, "Where does the mascot Ziggy live?", "lives in Pune")
    ask(page, "Where did the mascot Quokka move?", "moved to Nagpur")

    page.on("dialog", lambda dialog: dialog.accept())
    page.evaluate("document.querySelector('[aria-label=\"Delete memo.pdf\"]').click()")
    page.wait_for_selector("#documents-tab:text-matches('19')", state="attached")
    page.evaluate("document.querySelector('.turn:last-child .quote').click()")
    page.wait_for_selector("#source-note:has-text('There is no document')")
    page.evaluate("document.getElementById('panel').hidePopover()")
    ask(page, "Where did the mascot Quokka move, then?", "closely enough")


def check_scans(page: Page) -> None:
    letter = upload(
        page, "letter.pdf", with_scan("The cover letter is from Halden", "Kind regards")
    )
    assert "Page 2 was read with text recognition" in letter
    answer = ask(page, "What is the total due on invoice INV-20877?", "46,166.75")
    assert "letter.pdf" in answer
    assert "Page 1 was read" in upload(page, "sideways.pdf", sideways(SCAN))
    ask(page, "How long is the warranty on the desks?", "five-year warranty")


def check_models(page: Page, providers: Providers) -> None:
    question = "Which firm led the Series B round?"
    page.select_option("#model", "openai/gpt-6-luna")
    page.fill("#question", question)
    page.press("#question", "Enter")
    page.click("#key-dialog .plain")
    page.wait_for_selector(".turn:last-child .error:has-text('your own OpenAI API key')")
    for model, header, host in (
        ("openai/gpt-6-luna", "authorization", "api.openai.com"),
        ("anthropic/claude-haiku-5-5", "x-api-key", "api.anthropic.com"),
        ("google/gemini-helium", "authorization", "generativelanguage.googleapis.com"),
    ):
        providers.seen.clear()
        providers.refuse_next = True
        page.select_option("#model", model)
        page.fill("#question", question)
        page.press("#question", "Enter")
        page.wait_for_selector("#key-dialog[open]")
        page.fill("#key", "wrong")
        page.click("#key-dialog button >> nth=0")
        page.wait_for_selector('#key-label:has-text("didn\'t accept")')
        page.fill("#key", "right")
        page.click("#key-dialog button >> nth=0")
        page.wait_for_selector(".turn:last-child .facts:has-text('tokens')")
        answer = page.inner_text(".turn:last-child")
        assert "Summit Partners led it." in answer
        assert "$900" not in answer
        assert "1 statement was left out" in answer
        assert all(url.startswith(f"https://{host}/") for url, _, _ in providers.seen)
        assert providers.seen[-1][1][header].endswith("right")
        if host == "api.anthropic.com":
            assert providers.seen[-1][1]["anthropic-dangerous-direct-browser-access"] == "true"


def check_visit(browser: Browser, address: str, phone: bool) -> None:
    size = {"width": 390, "height": 664} if phone else {"width": 1280, "height": 800}
    context = browser.new_context(viewport=size, has_touch=phone, is_mobile=phone)
    providers = Providers()
    for host in ("api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com"):
        context.route(f"https://{host}/**", providers)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

    began = time.perf_counter()
    page.goto(address)
    page.wait_for_selector("#document-list li >> nth=17", state="attached", timeout=60_000)
    print(f"  ready in {time.perf_counter() - began:.1f} s")
    for check in (check_quotes, check_documents, check_scans, check_models):
        began = time.perf_counter()
        extra = {check_quotes: [phone], check_models: [providers]}.get(check, [])
        check(page, *extra)
        print(f"  {check.__name__.removeprefix('check_')} in {time.perf_counter() - began:.1f} s")
    errors = [error for error in errors if "401" not in error]  # the refused keys above
    assert errors == [], errors[:3]

    # A key typed here can't go anywhere else, from the page or from the worker.
    for place in (page, page.workers[0]):
        tried = place.evaluate("fetch('https://example.com').then(() => 'sent', () => 'blocked')")
        assert tried == "blocked", place
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    # What was asked and the choice of colors are still there on the next visit.
    page.evaluate("document.getElementById('theme').click()")
    page.reload()
    page.wait_for_selector("#document-list li >> nth=17", state="attached", timeout=60_000)
    assert page.evaluate("document.documentElement.dataset.theme") == "dark"
    assert "Which firm led" in page.evaluate("document.getElementById('questions').textContent")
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
