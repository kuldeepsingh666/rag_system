"""The files that people copy settings from must never hold a real key."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
SECRET = re.compile(r"^[# \t]*(\w*(?:KEYS?|SECRET|TOKEN|PASSWORD))[ \t]*=[ \t]*(\S+)", re.M)


def test_the_example_settings_hold_no_keys() -> None:
    filled_in = [name for name, _ in SECRET.findall((ROOT / ".env.example").read_text())]
    assert not filled_in, f"Take the value of {', '.join(filled_in)} out of .env.example."


def test_git_ignores_real_settings() -> None:
    ignored = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env*" in ignored
    assert "!.env.example" in ignored
