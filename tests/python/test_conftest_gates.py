"""Tests for the conftest gates that stop a short run from looking complete.

The binding tests skip when `cbls` is not built, and the tests guarded on
the `benchmarks` extra skip when it is not installed, and the CLI and runner
tests skip when their build target is missing; each would otherwise
leave a green summary indistinguishable from a full pass.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import support
from conftest import (
    BENCHMARK_IMPORTS,
    BINDING_MODULE,
    binding_test_files,
    files_skipping_on,
    imports_module,
    missing_imports,
)
from support import require_built


def test_an_absent_dependency_is_reported_missing() -> None:
    assert missing_imports(("definitely_not_a_package_xyz",)) == ["definitely_not_a_package_xyz"]


def test_an_importable_dependency_is_not_reported_missing() -> None:
    assert missing_imports(("json", "pathlib")) == []


def test_the_files_that_skip_on_a_missing_dependency_are_named(tmp_path: Path) -> None:
    (tmp_path / "test_guarded.py").write_text('pytest.importorskip("pyscipopt", reason="x")\n')
    (tmp_path / "test_plain.py").write_text("def test_x() -> None:\n    pass\n")
    assert files_skipping_on(["pyscipopt"], tmp_path) == ["test_guarded.py"]


def test_nothing_is_named_when_nothing_is_missing(tmp_path: Path) -> None:
    (tmp_path / "test_guarded.py").write_text('pytest.importorskip("pyscipopt")\n')
    assert files_skipping_on([], tmp_path) == []


def test_every_package_in_the_benchmarks_extra_is_watched() -> None:
    """Read off pyproject, so a package added to the extra cannot skip unannounced."""
    import re
    import tomllib
    from pathlib import Path

    pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    extra = pyproject["project"]["optional-dependencies"]["benchmarks"]
    declared = {re.split(r"[<>=!~\[ ]", requirement, maxsplit=1)[0] for requirement in extra}
    assert declared == set(BENCHMARK_IMPORTS)


def test_every_importorskipped_dependency_is_one_this_gate_watches() -> None:
    """A new `importorskip` on a third package would skip silently again.

    The gate can only announce what `BENCHMARK_IMPORTS` names, so the names in
    use and the names watched have to be the same set.
    """
    from pathlib import Path

    from conftest import IMPORTORSKIP

    guarded = {
        name
        for path in sorted(Path(__file__).parent.glob("test_*.py"))
        for name in IMPORTORSKIP.findall(path.read_text())
    }
    assert guarded <= set(BENCHMARK_IMPORTS), sorted(guarded - set(BENCHMARK_IMPORTS))


# --- the build-target gate (#475) -----------------------------------------------


def test_a_built_target_is_returned(tmp_path: Path) -> None:
    binary = tmp_path / "cbls"
    binary.write_text("")
    assert require_built(binary) == binary


def test_a_missing_target_skips_and_is_named_for_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CBLS_REQUIRE_BINDINGS", raising=False)
    monkeypatch.setattr(support, "skipped_unbuilt", [])
    with pytest.raises(pytest.skip.Exception, match="cbls_absent not built"):
        require_built(tmp_path / "cbls_absent")
    assert support.skipped_unbuilt == ["cbls_absent"]


def test_a_missing_target_fails_when_the_gate_requires_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CBLS_REQUIRE_BINDINGS", "1")
    with pytest.raises(pytest.fail.Exception, match="cbls_absent not built"):
        require_built(tmp_path / "cbls_absent")


def test_every_missing_target_skip_goes_through_the_gate() -> None:
    """A hand-written skip on a missing target would skip silently again."""
    raw = [
        path.name
        for path in sorted(Path(__file__).parent.glob("test_*.py"))
        if re.search(r"pytest\.skip\([^)]*not built", path.read_text())
    ]
    assert raw == []


# --- the binding gate ----------------------------------------------------------
#
# Which files are collect-ignored without `cbls`: prose naming the module
# must not count, and every import spelling must (see `imports_module`).


def test_a_file_that_only_mentions_the_module_in_prose_is_not_a_binding_test() -> None:
    text = '"""Prose that says import cbls without importing it."""\n'
    assert not imports_module(text, BINDING_MODULE)


def test_a_comment_naming_the_module_is_not_a_binding_test() -> None:
    assert not imports_module("# import cbls one day\nx = 1\n", BINDING_MODULE)


def test_a_plain_import_is_a_binding_test() -> None:
    assert imports_module("import cbls\n", BINDING_MODULE)


def test_an_aliased_import_is_a_binding_test() -> None:
    assert imports_module("import cbls as core\n", BINDING_MODULE)


def test_a_from_import_is_a_binding_test() -> None:
    """The spelling that aborts collection for the whole directory when missed."""
    assert imports_module("from cbls import Model\n", BINDING_MODULE)


def test_a_dynamic_import_is_a_binding_test() -> None:
    assert imports_module('importlib.import_module("cbls")\n', BINDING_MODULE)


@pytest.mark.parametrize(
    "text",
    [
        "import cbls._cbls_core\n",
        "from cbls import _cbls_core as cbls\n",
        "from cbls._cbls_core import Model\n",
        'importlib.import_module("cbls._cbls_core")\n',
    ],
)
def test_an_import_of_the_compiled_submodule_is_a_binding_test(text: str) -> None:
    assert imports_module(text, BINDING_MODULE)


def test_a_module_merely_prefixed_cbls_is_not_a_binding_test() -> None:
    assert not imports_module("import cbls_tools\n", BINDING_MODULE)


def test_an_unparseable_file_is_not_claimed_as_a_binding_test() -> None:
    """pytest reports the syntax error itself; guessing from a broken parse is
    how a real binding test gets ignored for a typo."""
    assert not imports_module("def (:\n", BINDING_MODULE)


def test_binding_test_files_names_only_the_importers(tmp_path: Path) -> None:
    (tmp_path / "test_binding.py").write_text("from cbls import Model\n")
    (tmp_path / "test_prose.py").write_text('"""about cbls."""\n')
    (tmp_path / "not_a_test.py").write_text("import cbls\n")
    assert binding_test_files(tmp_path) == ["test_binding.py"]


def test_a_prose_only_test_still_runs_when_the_bindings_are_absent(tmp_path: Path) -> None:
    """End to end, in a directory where `cbls` genuinely cannot be imported.

    conftest adds `../../build/python` relative to its own location, so a copy
    two levels below `tmp_path` finds no bindings.
    """
    root = tmp_path / "tests" / "python"
    root.mkdir(parents=True)
    # conftest imports support (the build-target gate), so both are copied.
    for name in ("conftest.py", "support.py"):
        (root / name).write_text((Path(__file__).parent / name).read_text())
    (root / "test_prose.py").write_text(
        '"""This suite mentions from cbls import Model in prose only."""\n\n'
        "def test_it_runs() -> None:\n    assert True\n"
    )
    (root / "test_real_binding.py").write_text(
        "from cbls import Model\n\ndef test_needs_bindings() -> None:\n    assert Model\n"
    )
    # An inherited CBLS_REQUIRE_BINDINGS=1 would raise UsageError before
    # collection, which is not what this test checks.
    env = {k: v for k, v in os.environ.items() if k != "CBLS_REQUIRE_BINDINGS"}
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", str(root), "-q", "-p", "no:cacheprovider"],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env=env,
    )
    # The prose file ran; the real binding file was ignored rather than aborting
    # collection for both.
    assert "1 passed" in completed.stdout, completed.stdout + completed.stderr
    assert "test_real_binding.py" in completed.stdout
    # Collection was not aborted: the missed-import failure mode exits 2 having
    # run nothing at all.
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Interrupted" not in completed.stdout
