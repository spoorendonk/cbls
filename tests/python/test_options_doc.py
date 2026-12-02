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
