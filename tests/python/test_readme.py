"""The README's examples run as written and print what they show (#478).

Each `python` block is run in a child process, as a reader would run it, and
each `console` command through `python -m cbls`, the pip-installed `cbls`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import cbls
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
N_SNIPPETS = 1


def _blocks(language: str) -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```$", README.read_text(), re.M | re.S)


def _env() -> dict[str, str]:
    return dict(os.environ, PYTHONPATH=str(Path(cbls.__file__).resolve().parents[1]))


def test_readme_has_the_snippets_run_below() -> None:
    # A block lost to a fence typo would otherwise drop out of the run unseen.
    assert len(_blocks("python")) == N_SNIPPETS
    assert len(_blocks("console")) == 1


@pytest.mark.parametrize("index", range(N_SNIPPETS))
def test_readme_snippet_runs_and_is_feasible(index: int) -> None:
    code = _blocks("python")[index] + "\nassert result.feasible\n"
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=_env()
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.strip(), "the snippet prints its result"


def test_readme_command_prints_the_lines_shown() -> None:
    """Each output line shown, `...` aside, is a line the command prints."""
    (console,) = _blocks("console")
    command, *shown = console.splitlines()
    args = command.removeprefix("$ ").split()
    assert args[0] == "cbls", command
    run = subprocess.run(
        [sys.executable, "-m", "cbls", *args[1:]],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        env=_env(),
    )

    assert run.returncode == 0, run.stdout + run.stderr
    printed = run.stdout.splitlines()
    for line in shown:
        if line != "...":
            assert line in printed, (line, run.stdout)
