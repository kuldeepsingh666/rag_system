"""Build the browser demo into site/, ready for GitHub Pages or any static host.

It needs only Python 3.12 or newer. Every download is pinned: packages for the browser here,
and Python packages in uv.lock. Try the result with `python3 -m http.server -d site`.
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

# Packages from npm: the folder they go in, their version, SHA-512, and the files to keep.
PACKAGES = {
    "pyodide": (
        "pyodide",
        "314.0.8",
        "74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ==",
        [
            "pyodide.mjs",
            "pyodide.asm.mjs",
            "pyodide.asm.wasm",
            "python_stdlib.zip",
            "pyodide-lock.json",
        ],
    ),
    "pdfjs-dist": (
        "scans",
        "6.5.438",
        "vg8Pw1x+AFKy4AMDvhuWl5cOYV8d698UoEANoFFhc79hqXDnZQqnOXoxw3HG907WHOg1JYOvLhP756boddFxpA==",
        [
            "LICENSE",
            "legacy/build/pdf.min.mjs",
            "legacy/build/pdf.worker.min.mjs",
            "wasm/jbig2.wasm",
            "wasm/openjpeg.wasm",
            "wasm/qcms_bg.wasm",
        ],
    ),
    "tesseract.js": (
        "scans",
        "7.0.0",
        "exPBkd+z+wM1BuMkx/Bjv43OeLBxhL5kKWsz/9JY+DXcXdiBjiAch0V49QR3oAJqCaL5qURE0vx9Eo+G5YE7mA==",
        ["LICENSE.md", "dist/tesseract.esm.min.js", "dist/worker.min.js"],
    ),
    # The page picks one of these three, depending on what the browser can do.
    "tesseract.js-core": (
        "scans",
        "7.0.0",
        "WnNH518NzmbSq9zgTPeoF8c+xmilS8rFIl1YKbk/ptuuc7p6cLNELNuPAzcmsYw450ca6bLa8j3t0VAtq435Vw==",
        [
            "tesseract-core-lstm.wasm.js",
            "tesseract-core-simd-lstm.wasm.js",
            "tesseract-core-relaxedsimd-lstm.wasm.js",
        ],
    ),
    "@tesseract.js-data/eng": (
        "scans",
        "1.0.0",
        "mbTumm6KQPUHyzTPQaF3ObXYnx0SqqfV2nabqFVQBwD6Kl7PhGSLSzOlfFTWy0P3BjghaSKA2W9GB19Jk+ZcTg==",
        ["4.0.0_best_int/eng.traineddata.gz"],
    ),
}
# Compiled wheels must match the Python inside Pyodide.
PYODIDE_TAG = "cp314-cp314-pyemscripten_2026_0_wasm32"

WHEELS = ("pydantic", "pydantic-core", "annotated-types", "typing-extensions", "typing-inspection")
PDF_WHEEL = "pypdf"
# These need a server, or packages with no browser build.
SERVER_ONLY = {"api", "cli", "evaluate", "metrics", "scans", "settings", "vectors", "__main__"}

PROVIDERS = (
    "https://api.openai.com https://api.anthropic.com https://generativelanguage.googleapis.com"
)
POLICY = (
    "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
    f"style-src 'self'; font-src 'self'; img-src 'self'; connect-src 'self' {PROVIDERS}; "
    "form-action 'none'; base-uri 'none'"
)
REPOSITORY = "https://github.com/kuldeepsingh666/rag_system"
# What the demo's page says instead of the server's.
CHANGES = {
    '<meta charset="utf-8">': '<meta charset="utf-8">\n'
    f'<meta http-equiv="Content-Security-Policy" content="{POLICY}">',
    "Every quote is checked against its document before you see it.": (
        "This demo runs the project&rsquo;s Python code in your browser, with no server. The "
        "documents are about a made-up company, and any you add stay on your device unless you "
        "choose an AI model."
    ),
    '<p id="links"></p>': f'<p id="links"><a href="{REPOSITORY}">See the code</a></p>',
    "Text, Markdown or PDF": "Text, Markdown or PDF, scanned ones too",
}


def download(url: str, algorithm: str, expected: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
        data: bytes = response.read()
    if hashlib.new(algorithm, data).hexdigest() != expected:
        raise SystemExit(f"{url} doesn't match its checksum.")
    return data


def add_package(name: str, target: Path) -> None:
    folder, version, sha512, files = PACKAGES[name]
    short = name.rpartition("/")[2]
    url = f"https://registry.npmjs.org/{name}/-/{short}-{version}.tgz"
    data = download(url, "sha512", base64.b64decode(sha512).hex())
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for file in files:
            member = archive.extractfile(f"package/{file}")
            if member is None:
                raise SystemExit(f"{name} {version} has no {file}.")
            place, _, base = file.rpartition("/")
            if base.startswith("LICENSE"):
                base = f"LICENSE-{short}.txt"
            kept = target / folder / ("wasm" if place == "wasm" else "") / base
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(member.read())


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
    for before, after in CHANGES.items():
        if page.count(before) != 1:
            raise SystemExit(f"index.html changed, and doesn't have this any more: {before}")
        page = page.replace(before, after)
    (SITE / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(ROOT / "demo" / "connection.js", SITE / "static" / "connection.js")


def add_version() -> None:
    """Move everything but the page into a folder named after its content.

    Browsers keep files for a while. A new name for every version stops them from showing a new
    page with the styles and scripts of an old one.
    """
    digest = hashlib.sha256()
    for file in sorted(SITE.rglob("*")):
        if file.is_file():
            digest.update(file.relative_to(SITE).as_posix().encode() + b"\0" + file.read_bytes())
    version = SITE / digest.hexdigest()[:10]
    version.mkdir()
    for folder in ("static", "demo"):
        (SITE / folder).rename(version / folder)
    page = (SITE / "index.html").read_text(encoding="utf-8")
    page = page.replace('"static/', f'"{version.name}/static/')
    (SITE / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    shutil.rmtree(SITE, ignore_errors=True)
    SITE.mkdir()
    add_page()
    demo = SITE / "demo"
    (demo / "wheels").mkdir(parents=True)
    for name in ("worker.js", "scans.js", "scanned_invoice.pdf"):
        shutil.copy(ROOT / "demo" / name, demo)
    add_app(demo / "app.zip")
    for package in PACKAGES:
        add_package(package, demo)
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
    add_version()
    (SITE / ".nojekyll").touch()  # stops GitHub Pages from processing the files
    size = sum(file.stat().st_size for file in SITE.rglob("*") if file.is_file())
    print(f"Built {SITE.relative_to(ROOT)}/, {size / 1e6:.1f} MB before compression.")


if __name__ == "__main__":
    main()
