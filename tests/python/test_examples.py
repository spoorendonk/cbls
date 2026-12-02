"""The example programs, the docs' CLI lines and modelling.md's blocks run (#470, #471, #492).

Each case is an example program the quick reference or the modelling page links,
a command line one of them shows, or a runnable `python` block of modelling.md,
run from the repository root in a child process, as a reader would run it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cbls
import pytest

ROOT = Path(__file__).resolve().parents[2]

# MINLPLib's best known (= optimal) objective for st_e38, bounds.csv; cbls reaches it.
ST_E38_BEST = 7197.727149


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    """`argv` under this interpreter, importing the cbls the tests import."""
    env = dict(os.environ, PYTHONPATH=str(Path(cbls.__file__).resolve().parents[1]))
    return subprocess.run(
        [sys.executable, *argv],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )


def _assert_near(objective: float, reference: float) -> None:
    # cbls reaches it in under 0.2 s, but a loaded host may stop the 2 s
    # solve short of it: allow 1 % above, and only feasibility noise below.
    assert reference * (1 - 1e-6) <= objective <= reference * 1.01


@pytest.mark.parametrize(
    ("command", "reference"),
    [
        ("examples/minlplib.py benchmarks/instances/minlplib/st_e38.nl", ST_E38_BEST),
        # MIPLIB's optimum is 15; the program asks for a feasible point only.
        ("examples/mip.py benchmarks/instances/miplib-fj/neos5.mps.gz", None),
        # The script checks its own routes; no List result is published (#469).
        ("examples/cvrp.py benchmarks/instances/cvrp/X/X-n115-k10.vrp", None),
    ],
)
def test_an_example_program_runs_and_verifies(command: str, reference: float | None) -> None:
    if command.startswith("examples/cvrp.py"):  # the one the modelling page shows
        assert f"\npython {command}\n" in (ROOT / "docs" / "examples" / "modelling.md").read_text()
    result = _run(command.split())

    assert result.returncode == 0, result.stdout + result.stderr
    assert "feasible  = True\n" in result.stdout
    assert "verify: PASS\n" in result.stdout
    if reference is not None:
        found = re.search(r"^objective = (\S+)$", result.stdout, re.M)
        assert found, result.stdout
        _assert_near(float(found[1]), reference)


MODELLING = ROOT / "docs" / "examples" / "modelling.md"
N_MODELLING_SNIPPETS = 2  # runnable; the CVRP block after them is a program's model part


@pytest.mark.parametrize("index", range(N_MODELLING_SNIPPETS))
def test_a_modelling_page_snippet_runs_and_is_feasible(index: int) -> None:
    blocks = re.findall(r"^```python\n(.*?)^```$", MODELLING.read_text(), re.M | re.S)
    # A block lost to a fence typo would otherwise drop out of the run unseen.
    assert len(blocks) == N_MODELLING_SNIPPETS + 1
    assert blocks[-1].startswith("routes = ")
    program = (ROOT / "examples" / "cvrp.py").read_text()
    assert [s for s in blocks[-1].splitlines() if s.strip() not in program] == []
    result = _run(["-c", blocks[index] + "\nassert result.feasible\n"])

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip(), "the snippet prints its result"


_ST_E38_CLI = "cbls benchmarks/instances/minlplib/st_e38.nl --time-limit 2 --threads 1 --seed 42"
_NEOS5_CLI = "cbls benchmarks/instances/miplib-fj/neos5.mps.gz --time-limit 2 --threads 1 --seed 42"
_ST_E38_NAMES = [f"x{i}" for i in range(4)]
_NEOS5_NAMES = [f"d{i}" for i in range(1, 64)]  # all 63 columns


def _human_result(names: list[str]) -> str:
    """The CLI's result block, `--quiet`: a blank line, then one value per variable."""
    values = "".join(rf"  {name} = -?\d+\.\d\d\n" for name in names)
    return (
        r"\nStatus:     feasible\nObjective:  (\S+)\n"
        r"Time:       \d+\.\d\ds \(\d+ iterations, stopped on time_limit\)\n"
        rf"Solution:\n{values}"
    )


@pytest.mark.parametrize(
    ("page", "command", "names", "reference"),
    [
        ("quickref.md", f"{_ST_E38_CLI} --quiet", _ST_E38_NAMES, ST_E38_BEST),
        ("quickref.md", f"{_NEOS5_CLI} --format jsonl --quiet", _NEOS5_NAMES, None),
    ],
    ids=["st_e38-human", "neos5-jsonl"],
)
def test_an_example_page_cli_command_runs_as_written(
    page: str, command: str, names: list[str], reference: float | None
) -> None:
    # The page shows this exact line; `python -m cbls` is the console script's entry.
    assert f"\n{command}\n" in (ROOT / "docs" / page).read_text()
    result = _run(["-m", *command.split()])

    assert result.returncode == 0, result.stdout + result.stderr
    if "--format jsonl" in command:
        lines = result.stdout.splitlines()
        assert len(lines) == 1, result.stdout
        record = json.loads(lines[0])
        assert list(record) == [
            "event",
            "feasible",
            "iterations",
            "objective",
            "solution",
            "status",
            "termination",
            "time",
        ]
        assert (record["event"], record["feasible"], record["status"]) == (
            "result",
            True,
            "feasible",
        )
        assert record["termination"] == "time_limit"
        assert list(record["solution"]) == sorted(names)  # sorted as text, as quickref.md says
        objective = float(record["objective"])
    else:
        found = re.fullmatch(_human_result(names), result.stdout)
        assert found, result.stdout
        objective = float(found[1])
    if reference is not None:
        _assert_near(objective, reference)
