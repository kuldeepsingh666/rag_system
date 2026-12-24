"""Build the browser demo into site/, ready for GitHub Pages or any static host.

It needs only Python 3.12 or newer. Every download is pinned: Python for the browser here,
and packages in uv.lock. Try the result with `python3 -m http.server -d site`.
"""

import base64
import hashlib
import io
import json
import shutil
import tarfile
import tomllib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
PACKAGE = ROOT / "src" / "rag_system"

PYODIDE = "314.0.8"
PYODIDE_SHA512 = (
    "74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ=="
)
PYODIDE_FILES = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
)
# Compiled wheels must match the Python inside Pyodide.
PYODIDE_TAG = "cp314-cp314-pyemscripten_2026_0_wasm32"

WHEELS = ("pydantic", "pydantic-core", "annotated-types", "typing-extensions", "typing-inspection")
PDF_WHEEL = "pypdf"
# These need a server, or packages with no browser build.
SERVER_ONLY = {"api", "cli", "evaluate", "metrics", "settings", "vectors", "__main__"}

PROVIDERS = (
    "https://api.openai.com https://api.anthropic.com https://generativelanguage.googleapis.com"
)
POLICY = (
    "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
    f"style-src 'self'; img-src 'self'; connect-src 'self' {PROVIDERS}; "
    "form-action 'none'; base-uri 'none'"
)
REPOSITORY = "https://github.com/kuldeepsingh666/rag_system"
NOTE = (
    "This demo runs the project&rsquo;s Python code in your browser, with no server. "
    "The documents are about a made-up company, and any you add stay on your device "
    f'unless you choose an AI model. <a href="{REPOSITORY}">See the code</a>'
)


def download(url: str, algorithm: str, expected: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
        data: bytes = response.read()
    if hashlib.new(algorithm, data).hexdigest() != expected:
        raise SystemExit(f"{url} doesn't match its checksum.")
    return data


def add_python(folder: Path) -> None:
    expected = base64.b64decode(PYODIDE_SHA512).hex()
    url = f"https://registry.npmjs.org/pyodide/-/pyodide-{PYODIDE}.tgz"
    folder.mkdir()
    with tarfile.open(fileobj=io.BytesIO(download(url, "sha512", expected))) as archive:
        for name in PYODIDE_FILES:
            member = archive.extractfile(f"package/{name}")
            if member is None:
                raise SystemExit(f"Pyodide {PYODIDE} has no {name}.")
            (folder / name).write_bytes(member.read())


def add_wheel(package: str, folder: Path) -> str:
    """Download the wheel that uv.lock pins, and return its file name."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    wheels = next(entry["wheels"] for entry in lock["package"] if entry["name"] == package)
    for wheel in wheels:
        name: str = wheel["url"].rpartition("/")[2]
        if name.endswith("-none-any.whl") or PYODIDE_TAG in name:
            algorithm, _, expected = wheel["hash"].partition(":")
            (folder / name).write_bytes(download(wheel["url"], algorithm, expected))
            return name
    raise SystemExit(f"uv.lock has no wheel of {package} that runs in a browser.")


def add_app(target: Path) -> None:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "demo" / "bridge.py", "bridge.py")
        for file in sorted(PACKAGE.glob("*.py")):
            if file.stem not in SERVER_ONLY:
                archive.write(file, f"rag_system/{file.name}")


def add_page() -> None:
    shutil.copytree(PACKAGE / "static", SITE / "static")
    page = (SITE / "static" / "index.html").read_text(encoding="utf-8")
    (SITE / "static" / "index.html").unlink()
    note = "Every quote is checked against its document before you see it."
    charset = '<meta charset="utf-8">'
    if page.count(note) != 1 or page.count(charset) != 1:
        raise SystemExit("index.html changed, so the demo's note and policy have no place to go.")
    page = page.replace(note, NOTE)
    page = page.replace(
        charset, f'{charset}\n<meta http-equiv="Content-Security-Policy" content="{POLICY}">'
    )
    (SITE / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(ROOT / "demo" / "connection.js", SITE / "static" / "connection.js")


def main() -> None:
    shutil.rmtree(SITE, ignore_errors=True)
    SITE.mkdir()
    add_page()
    demo = SITE / "demo"
    (demo / "wheels").mkdir(parents=True)
    shutil.copy(ROOT / "demo" / "worker.js", demo)
    add_app(demo / "app.zip")
    add_python(demo / "pyodide")
    files = {
        "wheels": [add_wheel(package, demo / "wheels") for package in WHEELS],
        "pdfWheel": add_wheel(PDF_WHEEL, demo / "wheels"),
    }
    (demo / "files.json").write_text(json.dumps(files))
    documents = {
        file.name: file.read_text(encoding="utf-8")
        for file in sorted((ROOT / "documents").glob("*.txt"))
    }
    (demo / "documents.json").write_text(json.dumps(documents, ensure_ascii=False), "utf-8")
    (SITE / ".nojekyll").touch()  # stops GitHub Pages from processing the files
    size = sum(file.stat().st_size for file in SITE.rglob("*") if file.is_file())
    print(f"Built {SITE.relative_to(ROOT)}/, {size / 1e6:.1f} MB before compression.")


if __name__ == "__main__":
    main()
