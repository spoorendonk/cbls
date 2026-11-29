"""Helpers the tests share, and the build-target gate conftest.py reports
(`require_built`). No `cbls` import here: conftest.py
finds binding tests by their own imports, so a test file that needs the
bindings must still import them itself."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

#: Tests that skipped for want of a build target, for conftest.py's summary.
skipped_unbuilt: list[str] = []


def require_built(binary: Path) -> Path:
    """`binary`, a target the root build makes, or a skip naming it.

    The gated build makes every target, so under CBLS_REQUIRE_BINDINGS=1 (the
    ```test fence) a missing one fails instead: a half-built tree would
    otherwise pass the gate with its CLI and runner tests skipped (#475).
    """
    if binary.is_file():
        return binary
    why = f"{binary.name} not built (looked at {binary})"
    if os.environ.get("CBLS_REQUIRE_BINDINGS") == "1":
        pytest.fail(f"CBLS_REQUIRE_BINDINGS=1, but {why}")
    skipped_unbuilt.append(binary.name)
    pytest.skip(why)


def vid(handle: int) -> int:
    """Variable id from a variable handle (negative, as the builders return)."""
    return -(handle + 1)


def run_scenario(script: str, name: str, timeout: float) -> subprocess.CompletedProcess[str]:
    """Run scenario `name` of test file `script` (its `__main__` block) in a
    child interpreter, under a hard deadline of `timeout` seconds."""
    env = dict(os.environ)
    # The child imports cbls directly, without conftest.py to place the
    # build directory on the path -- hand it this process's search path instead.
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    # Nearly every scenario assertion lives in the child, so an inherited
    # PYTHONOPTIMIZE would strip them and leave a child that prints OK and
    # exits 0 without having checked anything.
    env["PYTHONOPTIMIZE"] = "0"
    return subprocess.run(
        [sys.executable, os.path.abspath(script), name],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )
