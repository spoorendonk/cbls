"""The README's Python snippets run as written (#478).

Each `python` block is run in a child process, as a reader would run it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import cbls
import pytest

README = Path(__file__).resolve().parents[2] / "README.md"
N_SNIPPETS = 1


def _snippets() -> list[str]:
    return re.findall(r"^```python\n(.*?)^```$", README.read_text(), re.M | re.S)


def test_readme_has_the_snippets_run_below() -> None:
    # A block lost to a fence typo would otherwise drop out of the run unseen.
    assert len(_snippets()) == N_SNIPPETS


@pytest.mark.parametrize("index", range(N_SNIPPETS))
def test_readme_snippet_runs_and_is_feasible(index: int) -> None:
    code = _snippets()[index] + "\nassert result.feasible\n"
    env = dict(os.environ, PYTHONPATH=str(Path(cbls.__file__).resolve().parents[1]))
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.strip(), "the snippet prints its result"
