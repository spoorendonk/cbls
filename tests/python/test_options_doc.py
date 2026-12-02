"""docs/options.md shows both CLIs' `--help` verbatim and names every `cbls.solve` keyword.

The page is the options reference; `--help` and the signature are the source,
so a changed option, default or keyword fails here until the page follows.
"""

from __future__ import annotations

import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import cbls
from support import require_built

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "options.md"
CBLS_BINARY = ROOT / "build" / "cbls"


def _help_block(heading: str) -> str:
    """The ```text block under the `## <heading>` section of the page."""
    sections = PAGE.read_text().split("\n## ")
    matches = [s for s in sections if s.startswith(heading)]
    assert len(matches) == 1, f"one '## {heading}' section on {PAGE.name}"
    block = re.search(r"^```text\n(.*?)^```$", matches[0], re.M | re.S)
    assert block is not None, f"a text block under '## {heading}'"
    return block.group(1)


def test_page_shows_the_cpp_clis_help() -> None:
    run = subprocess.run(
        [str(require_built(CBLS_BINARY)), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
    )

    assert run.returncode == 0, run.stderr
    assert _help_block("C++ CLI") == run.stdout


def test_page_shows_the_python_clis_help() -> None:
    env = dict(os.environ, PYTHONPATH=str(Path(cbls.__file__).resolve().parents[1]))
    run = subprocess.run(
        [sys.executable, "-m", "cbls", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
        env=env,
    )

    assert run.returncode == 0, run.stderr
    assert _help_block("Python CLI") == run.stdout


def test_page_names_every_solve_keyword() -> None:
    page = PAGE.read_text()
    keywords = [name for name in inspect.signature(cbls.solve).parameters if name != "model"]

    assert [k for k in keywords if f"`{k}=" not in page] == []


def _help_default(text: str) -> object:
    """A `(default: ...)` as Python: `off` is None for a value flag, False for a switch."""
    word = text.split(" = ")[0]
    if word == "off":
        return None
    try:
        return int(word)
    except ValueError:
        return float(word)


def test_page_maps_flags_to_keywords_with_the_same_defaults() -> None:
    page = PAGE.read_text()
    mapping = re.findall(r"`(--[a-z-]+)` → `([a-z_]+)=", page)
    defaults = dict(
        re.findall(r"^  (--[a-z-]+)\b.*\(default: ([^)]*)\)$", _help_block("Python CLI"), re.M)
    )
    signature = inspect.signature(cbls.solve).parameters

    assert mapping, "a flag → keyword bullet on the page"
    for flag, keyword in mapping:
        want = _help_default(defaults[flag])
        got = signature[keyword].default
        assert got == want or (want is None and got is False), f"{flag} → {keyword}="
    assert "`--lns-interval` → `config.lns_interval`" in page
    assert cbls.SearchConfig().lns_interval == _help_default(defaults["--lns-interval"])
