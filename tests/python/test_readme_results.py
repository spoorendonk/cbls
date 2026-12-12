"""The README's results block: pinned to the committed rows, and the README to it.

The literals below pin the generator to the numbers its three records posted
(#255, #256, #442); `test_the_readme_block_is_the_generators_rendering` pins
the README to the generator, so together they pin the README.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from benchmarks import readme_results as rr
from benchmarks.minlplib import gm_ratio

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.fixture(scope="module")
def results() -> rr.Results:
    return rr.load_results()


def test_the_mipfeas_rows_give_the_posted_feasible_counts_and_integrals() -> None:
    mf = rr.mipfeas_summary()
    assert (mf.instances, mf.budget_seconds) == (211, 60.0)
    assert mf.feasible == {"cbls": 140, "cpsat": 175}
    assert mf.sgm["cbls"] == pytest.approx(0.383, abs=5e-4)
    assert mf.sgm["cpsat"] == pytest.approx(0.167, abs=5e-4)
    assert (mf.cpsat_version, mf.cbls_threads, mf.cpsat_workers) == ("9.15.6755", 16, 32)
    assert mf.record.run_date == "2026-11-02"
    assert mf.stopped_early == {"cbls": 0, "cpsat": 13}


def test_the_minlplib_rows_give_the_posted_gm_ratio() -> None:
    ml = rr.minlplib_summary()
    s = ml.score
    assert (s.n_roster, s.n_counted, s.n_scored) == (196, 195, 195)
    assert (s.cbls_feasible, s.scip_feasible, s.both_feasible, s.gm_pool) == (169, 187, 165, 165)
    assert s.gm_cbls == pytest.approx(3.6021, abs=5e-5)
    assert s.gm_scip == pytest.approx(2.1490, abs=5e-5)
    assert s.ratio == pytest.approx(1.6762, abs=5e-5)
    assert (s.wins, s.losses, s.ties) == (27, 62, 76)
    assert s.provenance.cbls_threads == 16
    assert s.provenance.budget.seconds == 60.0
    assert ml.record.run_date == "2026-11-26"
    assert ml.scip == rr.ScipRun(run_date="2026-11-01", threads=1, concurrent_solves=16)


def test_the_uc_chped_rows_give_the_posted_equal_time_counts() -> None:
    uc = rr.uc_chped_summary()
    assert len(uc.rows) == 24
    assert uc.lowest_integral("cbls") == 23
    not_lowest = [
        (r.instance, r.periods)
        for r in uc.rows
        if any(r.primal_integral["cbls"] >= r.primal_integral[m] for m in ("pwl", "exact"))
    ]
    assert not_lowest == [("ucp40", 3)]
    assert [uc.lowest_integral(m) for m in rr.UC_METHODS] == [23, 1, 0]
    assert [uc.best_final_gap(m) for m in rr.UC_METHODS] == [6, 21, 3]
    assert sorted({r.seeds for r in uc.rows}) == [1, 3]
    assert (uc.cbls_threads, uc.scip_threads, uc.scip_version) == (16, 16, "11.0.0 preview")
    assert uc.record.run_date == "2026-11-28"


def test_the_uc_hook_rows_give_the_posted_counts() -> None:
    """#473's read-out (comment 7257162734): the hook build lowest on every row; pwl best
    or tied on 18, the hook alone on 6, exact never alone."""
    uc = rr.uc_chped_summary(rr.UC_HOOK_DIR)
    assert len(uc.rows) == 24
    assert [uc.lowest_integral(m) for m in rr.UC_METHODS] == [24, 0, 0]
    assert [uc.best_final_gap(m) for m in rr.UC_METHODS] == [9, 18, 3]
    assert [uc.alone_final_gap(m) for m in rr.UC_METHODS] == [6, 15, 0]
    assert sorted(rr._uc_row_name(r) for r in uc.self_referenced()) == [
        "`ucp100-168p`",
        "`ucp13` T=12",
        "`ucp13` T=24",
        "`ucp13` T=6",
        "`ucp200-168p`",
        "`ucp200-48p`",
    ]
    ucp13_24 = next(r for r in uc.rows if (r.instance, r.periods) == ("ucp13", 24))
    assert ucp13_24.reference == pytest.approx(465473.00, abs=5e-3)
    assert (uc.cbls_threads, uc.scip_threads, uc.scip_version) == (16, 16, "11.0.0 preview")
    assert (uc.record.run_date, uc.record.engine_commit[:8]) == ("2026-11-29", "037743a9")


def test_the_readme_block_is_the_generators_rendering() -> None:
    """A stale or hand-edited README block fails here; regenerate it, never edit it."""
    assert rr.main(["--check", str(rr.README)]) == 0


def _line(body: str, prefix: str) -> str:
    return next(line for line in body.splitlines() if line.startswith(prefix))


def _bullet(body: str, prefix: str) -> str:
    """The bullet starting `- {prefix}`, its wrapped lines joined back into one."""
    lines = body.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"- {prefix}"))
    parts = [lines[start].removeprefix("- ")]
    for line in lines[start + 1 :]:
        if not line.startswith("  "):
            break
        parts.append(line.strip())
    return " ".join(parts)


def test_the_block_states_the_headline_numbers(results: rr.Results) -> None:
    body = rr.render(results)
    for text in (
        "| Benchmark | cbls | Best comparator | Reading |",
        "| 140 feasible, PI 0.383 | CP-SAT: 175 feasible, PI 0.167 | CP-SAT ahead |",
        "| 169 feasible, GM(gap+1) 3.60 | SCIP: 187 feasible, GM(gap+1) 2.15 | SCIP ahead |",
        "| cbls with the UC hook first to good solutions, Pedroso's method ends better |",
    ):
        assert text in body, text
    # Pedroso's method runs SCIP at its paper's gap limits, not SCIP's defaults (545608be).
    assert "defaults" not in body


def test_the_uc_chped_cells_read_across_with_each_arms_counts(results: rr.Results) -> None:
    """The README's UC-CHPED row is cbls with its UC hook (#503) against the SCIP arm ahead
    on the final gap, each cell the same two counts in the same order, counted over the
    results page's four arms so the two pages cannot disagree."""
    cells = [c.strip() for c in _line(rr.render(results), "| UC-CHPED").split("|")[1:-1]]
    assert cells[1] == (
        "with its UC hook (tuned on these rows): lowest PI on 24 of 24, "
        "best or tied final gap on 9 of 24"
    )
    assert cells[2] == (
        "Pedroso's method: lowest PI on 0 of 24, best or tied final gap on 18 of 24"
    )


def test_below_the_table_the_block_is_a_short_legend(results: rr.Results) -> None:
    """Setup, metrics and claims live on the results page; the README keeps a legend."""
    lines = rr.render(results).splitlines()
    prose = [line for line in lines if line and not line.startswith("|")]
    assert prose[0].startswith("PI: primal integral")
    assert len(prose) <= 3
    assert all(len(line) <= rr.PAGE_WIDTH for line in prose)


#: Every committed record's hardware, as the setup lines print it.
ON_3950X = "on AMD Ryzen 9 3950X (16 cores, 32 threads)"


def test_each_page_setup_names_its_runs_hardware(results: rr.Results) -> None:
    for body in (
        rr.render_mipfeas(results.mipfeas),
        rr.render_minlplib(results.minlplib),
        rr.render_uc_chped(results),
    ):
        setup = " ".join(body.split("\n\n")[0].split())
        assert ON_3950X in setup, setup


def test_the_results_page_uc_table_counts_both_cbls_runs_at_one_reference(
    results: rr.Results,
) -> None:
    """#503's expected counts: lowest PI, best or tied final gap, alone, for cbls without and
    with the hook, `pwl` and `exact`, all against the hook rows' reference."""
    uc = results.uc_joint
    assert uc.methods == ("cbls", "hook", "pwl", "exact")
    assert [uc.lowest_integral(m) for m in uc.methods] == [0, 24, 0, 0]
    assert [uc.best_final_gap(m) for m in uc.methods] == [3, 9, 18, 3]
    assert [uc.alone_final_gap(m) for m in uc.methods] == [0, 6, 15, 0]
    body = rr.render_uc_chped(results)
    setup = " ".join(body.split("\n\n")[0].split())
    assert setup.startswith(f"Run 2026-11-28 (cbls) and 2026-11-29 (with the UC hook) {ON_3950X}")
    assert "Each cbls run is the median of seeds 1, 2 and 42" in setup
    assert "| cbls with the UC hook | **24** | 9 | 6 |" in body


def test_a_row_the_run_without_the_hook_set_is_noted_by_construction(
    results: rr.Results,
) -> None:
    """`uc_joint` takes either cbls run's best seed gap: a row whose reference the run without
    the hook set is noted like the hook's own (#503)."""
    noted = [rr._uc_row_name(r) for r in results.uc_joint.self_referenced()]
    assert "`ucp40` T=6" not in noted
    lowest = {**results.uc_hook_effect.without_lowest_gap, ("ucp40", 6): 0.0}
    effect = replace(results.uc_hook_effect, without_lowest_gap=lowest)
    joint = rr.uc_joint(results.uc_hook, effect)
    names = [rr._uc_row_name(r) for r in joint.self_referenced()]
    assert "`ucp40` T=6" in names
    assert "`ucp40` T=6" in rr.render_uc_chped(replace(results, uc_joint=joint))


def test_the_readme_reading_names_the_run_without_the_hook_apart(results: rr.Results) -> None:
    """The README's cbls column is the hook run, so a lead by the run without it is named so."""
    rows = [replace(r, final_gap={**r.final_gap, "cbls": 0.0}) for r in results.uc_joint.rows]
    joint = replace(results.uc_joint, rows=rows)
    assert rr.uc_reading(joint, rr.UC_README_NAMES).endswith("cbls without the hook ends better")
    assert "cbls without the hook ends better" in rr.render(replace(results, uc_joint=joint))


def test_the_results_page_uc_table_refuses_runs_on_other_seeds(results: rr.Results) -> None:
    fields = dict(results.uc_hook.record.fields)
    seeds = fields["cbls_seeds"]
    assert isinstance(seeds, dict)
    fields["cbls_seeds"] = {**seeds, "1": [1, 2]}
    record = replace(results.uc_hook.record, fields=fields)
    with pytest.raises(rr.RefusedError, match="cbls seeds other than"):
        rr.render_uc_chped(replace(results, uc_hook=replace(results.uc_hook, record=record)))


def test_the_results_page_uc_table_refuses_runs_that_differ(results: rr.Results) -> None:
    other = replace(results.uc_hook.record, hardware="Ryzen 5 5600H, 6 cores / 12 threads")
    moved = replace(results, uc_hook=replace(results.uc_hook, record=other))
    with pytest.raises(rr.RefusedError, match="hardware other than"):
        rr.render_uc_chped(moved)
    fewer = replace(results.uc_hook, cbls_threads=8)
    with pytest.raises(rr.RefusedError, match="threads other than"):
        rr.render_uc_chped(replace(results, uc_hook=fewer))


def test_the_gm_definition_is_gm_ratios_measure() -> None:
    """A negative gap scores as 0 and only both-solved instances with a finite best known pool."""
    gm = _bullet(rr.render_metrics(), "GM(gap+1):")
    assert "geometric mean of 1 + % gap (negative as 0)" in gm
    assert "over instances both solve with a finite best known" in gm
    assert gm_ratio.gap_plus_one(-3.0) == 1.0
    assert "a win: the other's gap+1 over 1 % larger, else a tie" in gm
    assert "ratio below 1: cbls ahead" in gm


@pytest.mark.parametrize(
    ("cbls_gap", "scip_gap", "outcome"), [(0.0, 0.02, 1), (0.0, 0.005, 0), (0.02, 0.0, -1)]
)
def test_the_worded_win_rule_is_head_to_heads(
    cbls_gap: float, scip_gap: float, outcome: int
) -> None:
    """At gap+1 = 1, the other's gap+1 must exceed 1.01 for a win, as the bullet words it (#485)."""
    assert gm_ratio.WIN_FACTOR == 1.01
    assert gm_ratio.head_to_head(cbls_gap, scip_gap) == outcome


def test_the_metrics_state_the_integrals_resolution_and_range() -> None:
    """The integral's 0 is the best known from the start (#485)."""
    integral = _bullet(rr.render_metrics(), "Primal integral:")
    assert "0 (best known from the start) to 2 (never feasible)" in integral
    assert "the gap to the best known, averaged over the time limit" in integral
    assert "MIPfeas: geometric mean shifted 0.001" in integral


def test_results_md_reproduce_is_one_bash_block_naming_each_table() -> None:
    text = rr.RESULTS_PAGE.read_text()
    section = text[text.index("\n## Reproduce\n") :]
    assert section.startswith("\n## Reproduce\n\n```bash\n# README results table")
    assert section.endswith("```\n") and section.count("```") == 2
    assert (
        ".venv/bin/python benchmarks/readme_results.py --write README.md docs/results.md"
        " docs/uc-chped.md" in section
    )
    for name in ("MIPfeas", "MINLPLib", "UC-CHPED"):
        assert f"\n# {name}: rerun" in section, name


def test_results_md_blocks_are_the_generators_rendering() -> None:
    """A stale or hand-edited table on the page fails here; regenerate it, never edit it."""
    assert rr.main(["--check", str(rr.README), str(rr.RESULTS_PAGE), str(rr.UC_PAGE)]) == 0


@pytest.mark.parametrize(
    ("block", "arm"), [("uc-chped-rows", "uc_chped"), ("uc-chped-hook-rows", "uc_hook")]
)
def test_the_application_page_lists_every_uc_row_once(
    results: rr.Results, block: str, arm: str
) -> None:
    uc: rr.UcChped = getattr(results, arm)
    text = rr.UC_PAGE.read_text()
    begin, end = rr.markers(block)
    body = text[text.index(begin) + len(begin) : text.index(end)].strip().splitlines()
    rows = [line for line in body[2:] if line.startswith("| ")]
    assert len(rows) == len(uc.rows) == 24
    names = [row.split(" | ")[0].removeprefix("| ") for row in rows]
    assert sorted(names) == sorted(rr._uc_row_name(r) for r in uc.rows)
    # Bold follows the results page's counts: a strictly lowest primal integral, and a
    # final gap tied for lowest at 0.01 %.
    for i, method in enumerate(rr.UC_METHODS):
        cells = [row.split(" | ") for row in rows]
        assert sum(c[2 + i].startswith("**") for c in cells) == uc.lowest_integral(method)
        assert sum(c[5 + i].startswith("**") for c in cells) == uc.best_final_gap(method)


def test_a_hand_edited_uc_row_makes_check_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = rr.UC_PAGE.read_text()
    old = "| `ucp40` T=3 | 30 | 0.0214 |"
    assert text.count(old) == 1
    page = tmp_path / "uc-chped.md"
    page.write_text(text.replace(old, "| `ucp40` T=3 | 30 | 0.0213 |"))
    assert rr.main(["--check", str(page)]) == rr.EXIT_STALE
    assert "block 'uc-chped-rows' is stale" in capsys.readouterr().err


def test_the_minlplib_ratio_ci_is_a_t_interval_on_the_paired_logs() -> None:
    ml = rr.minlplib_summary()
    assert len(ml.log_ratios) == ml.score.gm_pool == 165
    ci = ml.ratio_ci()
    assert ci is not None
    assert ci == pytest.approx((1.1812, 2.3784), abs=5e-4)
    assert rr.t_quantile(0.975, 10) == pytest.approx(2.228139, abs=1e-6)
    assert rr.t_quantile(0.975, 1) == pytest.approx(12.706205, abs=1e-6)


@pytest.mark.parametrize(
    ("old", "new"),
    [("| 140 | 22 |", "| 140 | 23 |"), ("Ratio cbls/SCIP 1.676", "Ratio cbls/SCIP 1.677")],
)
def test_a_hand_edited_number_on_the_page_makes_check_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], old: str, new: str
) -> None:
    text = rr.RESULTS_PAGE.read_text()
    assert text.count(old) == 1, old
    page = tmp_path / "results.md"
    page.write_text(text.replace(old, new))
    assert rr.main(["--check", str(page)]) == rr.EXIT_STALE
    assert "is stale" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("140 feasible", "141 feasible"),
        ("GM(gap+1) 2.15", "GM(gap+1) 2.14"),
        ("lowest PI on 24 of 24,", "lowest PI on 23 of 24,"),
    ],
)
def test_a_hand_edited_number_makes_check_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], old: str, new: str
) -> None:
    text = rr.README.read_text()
    assert text.count(old) == 1, old
    readme = tmp_path / "README.md"
    readme.write_text(text.replace(old, new))
    assert rr.main(["--check", str(readme)]) == rr.EXIT_STALE
    assert "block 'results' is stale" in capsys.readouterr().err


def test_write_then_check_round_trips_and_keeps_the_rest(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{rr.BEGIN}\nold\n{rr.END}\noutro\n")
    assert rr.main(["--check", str(readme)]) == rr.EXIT_STALE
    assert rr.main(["--write", str(readme)]) == 0
    assert rr.main(["--check", str(readme)]) == 0
    text = readme.read_text()
    assert text.startswith(f"intro\n{rr.BEGIN}\n| Benchmark |")
    assert text.endswith(f"{rr.END}\noutro\n")
    assert [p.name for p in tmp_path.iterdir()] == ["README.md"]


@pytest.mark.parametrize(
    "text",
    ["no block\n", f"{rr.BEGIN}\n{rr.END}\n{rr.BEGIN}\n{rr.END}\n", f"{rr.END}\n{rr.BEGIN}\n"],
)
def test_a_readme_without_exactly_one_block_is_refused(tmp_path: Path, text: str) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(text)
    assert rr.main(["--check", str(readme)]) == rr.EXIT_REFUSED


def test_a_missing_readme_exits_refused_not_with_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert rr.main(["--check", str(tmp_path / "README.md")]) == rr.EXIT_REFUSED
    assert "refused:" in capsys.readouterr().err


def test_a_minlplib_refusal_exits_refused_not_with_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`gm_ratio` refuses with its own `RefusedError`, a different class from this module's."""

    def refuse() -> rr.Results:
        raise gm_ratio.RefusedError("mixed engine commits")

    monkeypatch.setattr(rr, "load_results", refuse)
    assert rr.main(["--check", str(rr.README)]) == rr.EXIT_REFUSED
    assert "refused: mixed engine commits" in capsys.readouterr().err


@pytest.mark.parametrize(
    "error", [ValueError("could not convert string to float: 'x'"), KeyError("instance")]
)
def test_a_loader_error_exits_refused_not_with_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    """A malformed cell or a missing column in the rows is a refusal too (#485)."""

    def fail() -> rr.Results:
        raise error

    monkeypatch.setattr(rr, "load_results", fail)
    assert rr.main(["--check", str(rr.README)]) == rr.EXIT_REFUSED
    assert "refused:" in capsys.readouterr().err


def test_a_rows_file_missing_a_column_exits_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`seed` renamed in the header: the loader's KeyError, refused rather than a traceback."""
    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    rows = directory / "primal_integral.csv"
    rows.write_text(rows.read_text().replace(",method,seed,", ",method,seeds,", 1))
    _rerecord(directory, "primal_integral.csv")
    monkeypatch.setattr(rr, "load_results", lambda: rr.uc_chped_summary(directory))
    assert rr.main([]) == rr.EXIT_REFUSED


def test_a_duplicate_scip_row_exits_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`campaign_report.load_scip` refuses a repeated instance with a plain ValueError."""
    directory = _copy(rr.MINLPLIB_DIR, tmp_path)
    scip = directory / "scip.csv"
    lines = scip.read_text().splitlines()
    scip.write_text("\n".join([*lines, lines[-1]]) + "\n")
    _rerecord(directory, "scip.csv")
    monkeypatch.setattr(rr, "load_results", lambda: rr.minlplib_summary(directory))
    assert rr.main([]) == rr.EXIT_REFUSED
    assert "appears twice" in capsys.readouterr().err


# --------------------------------------------------------------------------
# Edited copies of the committed rows.
# --------------------------------------------------------------------------


def _copy(source: Path, tmp_path: Path) -> Path:
    directory = tmp_path / source.name
    shutil.copytree(source, directory, ignore=shutil.ignore_patterns("__pycache__"))
    return directory


def _rerecord(directory: Path, name: str) -> None:
    """Re-pin `name`'s sha256 in the run record, so only the edit under test is refused."""
    path = directory / rr.RUN_RECORD
    record = json.loads(path.read_text())
    record["rows"][name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    path.write_text(json.dumps(record))


Rows = list[dict[str, str]]


def _edit_rows(directory: Path, name: str, edit: Callable[[Rows], Rows]) -> None:
    """Rewrite a rows file through `edit`, keeping its `#` header block, and re-record it."""
    path = directory / name
    lines = path.read_text().splitlines()
    comments = [line for line in lines if line.startswith("#")]
    reader = csv.DictReader(line for line in lines if not line.startswith("#"))
    fields = list(reader.fieldnames or [])
    rows = edit(list(reader))
    with path.open("w", newline="") as fh:
        fh.writelines(f"{line}\n" for line in comments)
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _rerecord(directory, name)


def test_rows_changed_after_their_record_are_refused(tmp_path: Path) -> None:
    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    rows = directory / "primal_integral.csv"
    rows.write_text(rows.read_text().replace("ucp40,3,30", "ucp40,3,31", 1))
    with pytest.raises(rr.RefusedError, match="primal_integral.csv has sha256"):
        rr.uc_chped_summary(directory)


def test_a_rows_file_the_record_does_not_list_is_refused(tmp_path: Path) -> None:
    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    (directory / "other.csv").write_text("x\n")
    path = directory / rr.RUN_RECORD
    record = json.loads(path.read_text())
    record["rows"] = {"other.csv": hashlib.sha256(b"x\n").hexdigest()}
    path.write_text(json.dumps(record))
    with pytest.raises(rr.RefusedError, match=r"primal_integral.csv is not in the run record"):
        rr.uc_chped_summary(directory)


def test_a_missing_rows_file_is_refused(tmp_path: Path) -> None:
    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    (directory / "primal_integral.csv").unlink()
    with pytest.raises(rr.RefusedError, match="primal_integral.csv"):
        rr.uc_chped_summary(directory)


def test_an_unreadable_run_record_is_refused(tmp_path: Path) -> None:
    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    (directory / rr.RUN_RECORD).write_text("{ not json")
    with pytest.raises(rr.RefusedError, match=rr.RUN_RECORD):
        rr.uc_chped_summary(directory)


def _fail_verification(rows: Rows) -> Rows:
    """The first feasible cbls row, as the scorer writes one the verifier rejected."""
    row = next(r for r in rows if r["engine"] == "cbls" and r["status"] == "feasible")
    row.update(
        verification="fail",
        verification_reason="row_violation",
        failure_reason="verification fail: row_violation",
        objective="",
        final_gap="nan",
        primal_integral="nan",
    )
    return rows


def test_a_row_that_failed_verification_publishes_no_score(tmp_path: Path) -> None:
    """`primal_integral.summarize` leaves a withheld row out of every aggregate."""
    directory = _copy(rr.MIPFEAS_DIR, tmp_path)
    _edit_rows(directory, "comparison.csv", _fail_verification)
    mf = rr.mipfeas_summary(directory)
    assert mf.feasible == {"cbls": 139, "cpsat": 175}
    assert math.isfinite(mf.sgm["cbls"])


def _drop_instance(rows: Rows) -> Rows:
    return [r for r in rows if r["instance"] != rows[0]["instance"]]


def _repeat_cbls_row(rows: Rows) -> Rows:
    return [*rows, next(r for r in rows if r["engine"] == "cbls")]


@pytest.mark.parametrize(
    ("edit", "refusal"),
    [(_drop_instance, "missing from the rows"), (_repeat_cbls_row, "rows, not one")],
)
def test_mipfeas_rows_that_are_not_one_per_held_out_instance_and_engine_are_refused(
    tmp_path: Path, edit: Callable[[Rows], Rows], refusal: str
) -> None:
    directory = _copy(rr.MIPFEAS_DIR, tmp_path)
    _edit_rows(directory, "comparison.csv", edit)
    with pytest.raises(rr.RefusedError, match=refusal):
        rr.mipfeas_summary(directory)


def test_cpsat_rows_not_at_its_defaults_are_refused(tmp_path: Path) -> None:
    def tuned(rows: Rows) -> Rows:
        for r in rows:
            r["config"] = r["config"].replace("workers=0", "workers=8")
        return rows

    directory = _copy(rr.MIPFEAS_DIR, tmp_path)
    _edit_rows(directory, "comparison.csv", tuned)
    with pytest.raises(rr.RefusedError, match="not at its defaults"):
        rr.mipfeas_summary(directory)


def _first_cbls_row(rows: Rows) -> dict[str, str]:
    return next(r for r in rows if r["engine"] == "cbls")


def test_a_mipfeas_table_with_a_job_that_never_ran_is_refused(tmp_path: Path) -> None:
    """`primal_integral.py` banners it INCOMPLETE RUN; its aggregates cover only what ran (#485)."""

    def never_ran(rows: Rows) -> Rows:
        row = _first_cbls_row(rows)
        for key in row:
            if key not in ("instance", "engine", "reference_value", "reference_kind"):
                row[key] = ""
        row.update(status="not_run", provenance="n/a", verification_reason="not_run")
        return rows

    directory = _copy(rr.MIPFEAS_DIR, tmp_path)
    _edit_rows(directory, "comparison.csv", never_ran)
    with pytest.raises(rr.RefusedError, match=r"INCOMPLETE RUN \(cbls: 1 not run\)"):
        rr.mipfeas_summary(directory)


def test_a_mipfeas_table_with_a_killed_cbls_row_still_renders(
    tmp_path: Path, results: rr.Results
) -> None:
    """A killed row has an empty config cell, no evidence on the thread count (#485)."""

    def killed(rows: Rows) -> Rows:
        row = _first_cbls_row(rows)
        for key in row:
            if key not in ("instance", "engine", "reference_value", "reference_kind"):
                row[key] = ""
        row.update(
            status="killed",
            final_gap="2",
            below_reference="0",
            primal_integral="2",
            shape_agreement="not_compared",
            verification="not_applicable",
            verification_marginal="0",
            failure_reason="killed: exceeded 960.0s wall clock",
            provenance="unknown",
        )
        return rows

    directory = _copy(rr.MIPFEAS_DIR, tmp_path)
    _edit_rows(directory, "comparison.csv", killed)
    mf = rr.mipfeas_summary(directory)
    assert mf.cbls_threads == 16
    assert "| MIPfeas: 211 MIPLIB instances" in rr.render(replace(results, mipfeas=mf))


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("roster.csv", "30n20b8,302.0,", "30n20b8,303.0,"),
        ("tuned.txt", "\nenlight_hard", "\n#\nenlight_hard"),
    ],
)
def test_mipfeas_roster_files_changed_after_their_record_are_refused(
    tmp_path: Path, name: str, old: str, new: str
) -> None:
    """Every file the MIPfeas summary reads is pinned, the roster and tuning set too (#485)."""
    directory = _copy(rr.MIPFEAS_DIR, tmp_path)
    path = directory / name
    assert path.read_text().count(old) == 1, old
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(rr.RefusedError, match=f"{name} has sha256"):
        rr.mipfeas_summary(directory)


@pytest.mark.parametrize("name", ["roster.csv", "tuned.txt"])
def test_a_mipfeas_record_not_listing_a_roster_file_is_refused(tmp_path: Path, name: str) -> None:
    directory = _copy(rr.MIPFEAS_DIR, tmp_path)
    path = directory / rr.RUN_RECORD
    record = json.loads(path.read_text())
    del record["rows"][name]
    path.write_text(json.dumps(record))
    with pytest.raises(rr.RefusedError, match=f"{name} is not in the run record"):
        rr.mipfeas_summary(directory)


def _drop_pair(rows: Rows) -> Rows:
    return [r for r in rows if (r["instance"], r["periods"]) != ("ucp40", "3")]


def _drop_seed(rows: Rows) -> Rows:
    return [r for r in rows if (r["instance"], r["periods"], r["seed"]) != ("ucp40", "3", "2")]


@pytest.mark.parametrize(
    ("edit", "refusal"),
    [(_drop_pair, "missing from the rows"), (_drop_seed, "cbls seeds")],
)
def test_uc_chped_rows_short_of_the_roster_or_its_seeds_are_refused(
    tmp_path: Path, edit: Callable[[Rows], Rows], refusal: str
) -> None:
    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    _edit_rows(directory, "primal_integral.csv", edit)
    with pytest.raises(rr.RefusedError, match=refusal):
        rr.uc_chped_summary(directory)


def test_uc_cells_against_two_references_are_refused(tmp_path: Path) -> None:
    def two_references(rows: Rows) -> Rows:
        next(r for r in rows if r["method"] == "pwl")["reference"] = "1.0"
        return rows

    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    _edit_rows(directory, "primal_integral.csv", two_references)
    with pytest.raises(rr.RefusedError, match="against references"):
        rr.uc_chped_summary(directory)


def test_a_hook_reference_above_the_generic_ones_is_refused(results: rr.Results) -> None:
    """The pages say the hook table's reference is the lowest over both cbls runs (#501)."""
    rr.check_hook_reference(results.uc_chped, results.uc_hook)
    first = results.uc_hook.rows[0]
    raised = replace(first, reference=first.reference * 1.01)
    hook = replace(results.uc_hook, rows=[raised, *results.uc_hook.rows[1:]])
    with pytest.raises(rr.RefusedError, match=f"reference above .* on {first.instance}"):
        rr.check_hook_reference(results.uc_chped, hook)


def test_the_generator_refuses_a_hook_reference_above_the_generic_ones(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """load_results runs the check, not only the tests: no page renders from such rows."""
    summary = rr.uc_chped_summary

    def raised(directory: Path = rr.UC_CHPED_DIR) -> rr.UcChped:
        uc = summary(directory)
        if directory != rr.UC_HOOK_DIR:
            return uc
        first = replace(uc.rows[0], reference=uc.rows[0].reference * 1.01)
        return replace(uc, rows=[first, *uc.rows[1:]])

    monkeypatch.setattr(rr, "uc_chped_summary", raised)
    assert rr.main(["--check", str(rr.README)]) == rr.EXIT_REFUSED
    assert "reference above" in capsys.readouterr().err


def test_the_hook_effect_gives_the_posted_comparison(results: rr.Results) -> None:
    """#473's joint table: against one reference, the hook build's median PI is below the
    generic run's on 23 rows and the same as printed (0.0002) on ucp13 T=1; its final gap
    below on all but the three all-0.00 rows."""
    effect = results.uc_hook_effect
    assert len(effect.rows) == 24
    assert all(w[0] < wo[0] for _, wo, w in effect.rows)
    same_pi = [rr._uc_row_name(r) for r, wo, w in effect.rows if round(wo[0], 4) == round(w[0], 4)]
    assert same_pi == ["`ucp13` T=1"]
    tied = [rr._uc_row_name(r) for r, wo, w in effect.rows if rr._shown(wo[1]) == rr._shown(w[1])]
    assert tied == ["`ucp13` T=1", "`ucp13` T=3", "`ucp40` T=1"]
    ucp200_24 = next(x for x in effect.rows if (x[0].instance, x[0].periods) == ("ucp200", 24))
    assert ucp200_24[1][1] == pytest.approx(6.04, abs=5e-3)
    assert ucp200_24[2][1] == pytest.approx(0.87, abs=5e-3)
    body = rr.render_uc_hook_effect(effect)
    assert (
        "| Lower primal integral, cbls runs only (ties at 4 decimals to neither) | 0 | 23 | - | - |"
        in body
    )
    assert (
        "| Lower final gap, cbls runs only (ties at 0.01 % to neither) | 0 | 21 | - | - |" in body
    )
    # pwl's and exact's medians over the hook rows' own cells, at the same reference.
    assert "| Median primal integral over the rows | 0.0244 | 0.0036 | 0.0581 | 0.4562 |" in body
    assert "| Median final gap % over the rows | 2.09 | 0.24 | - | - |" in body
    assert body.startswith(
        "| Against the hook table's reference (24 rows) | cbls without the hook | cbls with it"
        " | pwl | exact |"
    )
    assert "equal-time-hook/without_hook.csv" in body
    assert "equal-time-hook/primal_integral.csv" in body


def _drop_without_hook_seed(rows: Rows) -> Rows:
    return [r for r in rows if (r["instance"], r["periods"], r["seed"]) != ("ucp40", "3", "2")]


def _move_reference(rows: Rows) -> Rows:
    rows[0]["reference"] = "1.0"
    return rows


def _other_commit(rows: Rows) -> Rows:
    for r in rows:
        r["solver"] = "cbls 037743a9"
    return rows


def _other_budget(rows: Rows) -> Rows:
    rows[0]["budget_s"] = "11"
    return rows


def _scip_method(rows: Rows) -> Rows:
    rows[0]["method"] = "pwl"
    return rows


def _drop_without_hook_row(rows: Rows) -> Rows:
    return [r for r in rows if (r["instance"], r["periods"]) != ("ucp40", "3")]


def _no_incumbent(rows: Rows) -> Rows:
    for r in rows:
        if (r["instance"], r["periods"]) == ("ucp40", "3"):
            r["final_gap_pct"] = ""
    return rows


def _better_than_generic(rows: Rows) -> Rows:
    """ucp13 T=24's reference moved down, so its gaps can only have risen."""
    for r in rows:
        if (r["instance"], r["periods"]) == ("ucp13", "24"):
            r["final_gap_pct"] = "0.0"
    return rows


def _other_runs(rows: Rows) -> Rows:
    """ucp40 T=3's reference is the same in both tables, so its medians must be too."""
    for r in rows:
        if (r["instance"], r["periods"]) == ("ucp40", "3"):
            r["primal_integral"] = "0.5"
    return rows


@pytest.mark.parametrize(
    ("edit", "refusal"),
    [
        (_drop_without_hook_seed, "seeds other than"),
        (_move_reference, "reference other than"),
        (_other_commit, "rows at commit"),
        (_other_budget, "budget other than"),
        (_other_runs, "at the generic reference, not the generic table's runs"),
        (_scip_method, "not one cbls run's rows"),
        (_drop_without_hook_row, "rows differ"),
        (_no_incumbent, "no cbls run with an incumbent"),
        (_better_than_generic, "below the generic table's"),
    ],
)
def test_without_hook_rows_not_the_generic_runs_at_the_hook_reference_are_refused(
    results: rr.Results,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: Callable[[Rows], Rows],
    refusal: str,
) -> None:
    directory = _copy(rr.UC_HOOK_DIR, tmp_path)
    _edit_rows(directory, rr.UC_WITHOUT_HOOK, edit)
    monkeypatch.setattr(rr, "UC_HOOK_DIR", directory)
    with pytest.raises(rr.RefusedError, match=refusal):
        rr.uc_hook_effect(results.uc_chped, results.uc_hook)


def test_hook_rows_other_than_the_generic_ones_are_refused(results: rr.Results) -> None:
    hook = replace(results.uc_hook, rows=results.uc_hook.rows[1:])
    with pytest.raises(rr.RefusedError, match="rows differ"):
        rr.check_hook_reference(results.uc_chped, hook)


def test_uc_chped_stand_in_rows_record_no_threads() -> None:
    """A stand-in (row, method) has no driver record, so no thread count to state (#485)."""
    with (rr.UC_CHPED_DIR / "primal_integral.csv").open(newline="") as fh:
        stand_ins = [r for r in csv.DictReader(fh) if r["status"].startswith(rr.STAND_IN)]
    assert [(r["instance"], r["method"], r["threads"]) for r in stand_ins] == [
        ("ucp100-168p", "exact", ""),
        ("ucp200-168p", "pwl", ""),
    ]


def test_a_recorded_scip_row_with_no_threads_is_refused(tmp_path: Path) -> None:
    def unthreaded(rows: Rows) -> Rows:
        next(r for r in rows if r["method"] == "pwl" and r["threads"])["threads"] = ""
        return rows

    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    _edit_rows(directory, "primal_integral.csv", unthreaded)
    with pytest.raises(rr.RefusedError, match="where one count was expected"):
        rr.uc_chped_summary(directory)


def test_a_uc_scorer_that_fails_to_load_is_not_left_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A half-run module left in sys.modules would be served to the next call (#485)."""
    broken = tmp_path / "score.py"
    broken.write_text("raise RuntimeError('broken scorer')\n")
    monkeypatch.setattr(rr, "UC_SCORE", broken)
    monkeypatch.delitem(sys.modules, "benchmarks_uc_chped_score", raising=False)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="broken scorer"):
            rr.uc_roster()
        assert "benchmarks_uc_chped_score" not in sys.modules


def _restamp(directory: Path, stamp: str, key: str, value: str) -> None:
    path = directory / stamp
    lines = [
        f"{key}={value}" if line.partition("=")[0] == key else line
        for line in path.read_text().splitlines()
    ]
    path.write_text("\n".join(lines) + "\n")
    _rerecord(directory, stamp)


def test_a_cbls_budget_other_than_scips_is_refused(tmp_path: Path) -> None:
    directory = _copy(rr.MINLPLIB_DIR, tmp_path)
    _restamp(directory, "cbls/stamp.txt", "time-limit", "30")
    with pytest.raises(gm_ratio.RefusedError, match="budgets differ"):
        rr.minlplib_summary(directory)


def test_a_minlplib_run_with_no_recorded_budget_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rr, "scip_budget", lambda _scip: None)
    monkeypatch.setattr(rr, "staging_budget", lambda _stage: None, raising=False)
    with pytest.raises(rr.RefusedError, match="no budget"):
        rr.minlplib_summary()


def test_a_cbls_stamp_for_another_roster_is_refused(tmp_path: Path) -> None:
    directory = _copy(rr.MINLPLIB_DIR, tmp_path)
    _restamp(directory, "cbls/stamp.txt", "roster", "0" * 16)
    with pytest.raises(rr.RefusedError, match="roster"):
        rr.minlplib_summary(directory)


def _set_record_field(directory: Path, key: str, value: object) -> None:
    path = directory / rr.RUN_RECORD
    record = json.loads(path.read_text())
    if value is None:
        del record[key]
    else:
        record[key] = value
    path.write_text(json.dumps(record))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("scip_run_date", None),
        ("scip_run_date", "1 Nov 2026"),
        ("scip_threads", None),
        ("scip_threads", 0),
        ("scip_threads", True),
        ("scip_concurrent_solves", "16"),
    ],
)
def test_a_minlplib_record_without_how_scip_ran_is_refused(
    tmp_path: Path, key: str, value: object
) -> None:
    directory = _copy(rr.MINLPLIB_DIR, tmp_path)
    _set_record_field(directory, key, value)
    with pytest.raises(rr.RefusedError, match=key):
        rr.minlplib_summary(directory)


@pytest.mark.parametrize("value", [None, "11.0.1 preview", "preview"])
def test_a_uc_chped_scip_version_other_than_the_rows_is_refused(
    tmp_path: Path, value: object
) -> None:
    directory = _copy(rr.UC_CHPED_DIR, tmp_path)
    _set_record_field(directory, "scip_version", value)
    with pytest.raises(rr.RefusedError, match="scip_version"):
        rr.uc_chped_summary(directory)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        16,
        "AMD Ryzen 9 3950X",
        "AMD Ryzen 9 3950X, 32 threads",
        ", 1 cores / 1 threads",
        "AMD\nRyzen, 16 cores / 32 threads",
        "AMD Ryzen 9 3950X, 32 cores / 16 threads",
    ],
)
@pytest.mark.parametrize(
    ("source", "summary"),
    [
        (rr.MIPFEAS_DIR, rr.mipfeas_summary),
        (rr.MINLPLIB_DIR, rr.minlplib_summary),
        (rr.UC_CHPED_DIR, rr.uc_chped_summary),
    ],
)
def test_a_run_record_that_does_not_name_its_hardware_is_refused(
    tmp_path: Path, source: Path, summary: Callable[[Path], object], value: object
) -> None:
    directory = _copy(source, tmp_path)
    _set_record_field(directory, "hardware", value)
    with pytest.raises(rr.RefusedError, match="hardware"):
        summary(directory)


@pytest.mark.parametrize("value", [None, " "])
@pytest.mark.parametrize(
    ("source", "summary"),
    [
        (rr.MIPFEAS_DIR, rr.mipfeas_summary),
        (rr.MINLPLIB_DIR, rr.minlplib_summary),
        (rr.UC_CHPED_DIR, rr.uc_chped_summary),
    ],
)
def test_hardware_without_a_source_record_is_refused(
    tmp_path: Path, source: Path, summary: Callable[[Path], object], value: object
) -> None:
    directory = _copy(source, tmp_path)
    _set_record_field(directory, "hardware_source", value)
    with pytest.raises(rr.RefusedError, match="hardware_source"):
        summary(directory)


def test_cpsat_rows_with_more_than_one_worker_count_are_refused(tmp_path: Path) -> None:
    def mixed(rows: Rows) -> Rows:
        next(r for r in rows if r["engine"] == "cpsat" and r["threads_used"])["threads_used"] = "8"
        return rows

    directory = _copy(rr.MIPFEAS_DIR, tmp_path)
    _edit_rows(directory, "comparison.csv", mixed)
    with pytest.raises(rr.RefusedError, match="one worker count"):
        rr.mipfeas_summary(directory)


# --------------------------------------------------------------------------
# Readings.
# --------------------------------------------------------------------------


def _row(cbls: float, pwl: float, cbls_gap: float, pwl_gap: float) -> rr.UcRow:
    return rr.UcRow(
        instance="x",
        periods=1,
        budget_seconds=10.0,
        reference=1.0,
        primal_integral={"cbls": cbls, "pwl": pwl, "exact": 1.0},
        final_gap={"cbls": cbls_gap, "pwl": pwl_gap, "exact": None},
        lowest_cbls_gap=cbls_gap,
        seeds=1,
    )


def _uc(*rows: rr.UcRow) -> rr.UcChped:
    record = rr.RunRecord(
        run_date="2026-01-01", engine_commit="0" * 40, hardware="cpu, 1 cores / 1 threads"
    )
    return rr.UcChped(
        rows=list(rows), scip_version="v", cbls_threads=1, scip_threads=1, record=record
    )


@pytest.mark.parametrize(
    ("uc", "reading"),
    [
        (
            _uc(_row(0.1, 0.2, 1.0, 0.5)),
            "cbls first to good solutions, Pedroso's method ends better",
        ),
        (_uc(_row(0.1, 0.2, 0.5, 1.0)), "cbls first to good solutions and ends better"),
        (
            _uc(_row(0.3, 0.2, 1.0, 0.5)),
            "Pedroso's method first to good solutions and ends better",
        ),
        (
            _uc(_row(0.1, 0.2, 0.5, 1.0), _row(0.3, 0.2, 1.0, 0.5)),
            "cbls and Pedroso's method level on the primal integral and the final gap",
        ),
        (
            _uc(_row(0.1, 0.2, 0.5, 1.0), _row(0.3, 0.2, 0.5, 1.0)),
            "cbls and Pedroso's method level on the primal integral, cbls ends better",
        ),
    ],
)
def test_the_uc_reading_follows_the_counts(uc: rr.UcChped, reading: str) -> None:
    assert rr.uc_reading(uc) == reading


def test_a_row_is_self_referenced_by_cbls_best_seed_not_its_median() -> None:
    # score.py's reference is the lowest objective any run reached: the best seed's.
    median_above = replace(_row(0.1, 0.2, 0.4, 1.0), lowest_cbls_gap=0.0, seeds=3)
    pwl_at_reference = replace(median_above, final_gap={"cbls": 0.4, "pwl": 0.0, "exact": None})
    assert _uc(median_above, pwl_at_reference).self_referenced() == [median_above]


@pytest.mark.parametrize(
    ("cbls", "other", "digits", "words"),
    [
        (0.1, 0.2, 3, "ahead of"),
        (0.2, 0.1, 3, "behind"),
        (0.2, 0.2, 3, "level with"),
        (math.nan, 0.2, 3, "not comparable with"),
        # Compared as printed (#485): both shown 0.390, and 1.004 shown 1.00.
        (0.3901, 0.3904, 3, "level with"),
        (1.004, 1.0, 2, "level with"),
        (1.006, 1.0, 2, "behind"),
        (0.3894, 0.3904, 3, "ahead of"),
    ],
)
def test_the_claims_direction_follows_the_summary_as_printed(
    cbls: float, other: float, digits: int, words: str
) -> None:
    assert rr.standing(cbls, other, digits) == words


@pytest.mark.parametrize(("cbls", "cpsat"), [(0.2, 0.2), (0.3901, 0.3904)])
def test_a_level_mipfeas_summary_reads_level_in_the_cell(
    results: rr.Results, cbls: float, cpsat: float
) -> None:
    level = replace(results.mipfeas, sgm={"cbls": cbls, "cpsat": cpsat})
    body = rr.render(replace(results, mipfeas=level))
    assert _line(body, "| MIPfeas").endswith("| cbls level with CP-SAT |")


def test_a_minlplib_ratio_shown_as_one_reads_level(results: rr.Results) -> None:
    shown_one = replace(results.minlplib.score, ratio=1.004)
    body = rr.render(replace(results, minlplib=replace(results.minlplib, score=shown_one)))
    assert _line(body, "| MINLPLib").endswith("| cbls level with SCIP |")


def test_a_minlplib_ratio_with_no_pool_reads_not_comparable(results: rr.Results) -> None:
    empty = replace(results.minlplib.score, ratio=math.nan, gm_cbls=math.nan, gm_scip=math.nan)
    body = rr.render(replace(results, minlplib=replace(results.minlplib, score=empty)))
    assert _line(body, "| MINLPLib").endswith("| cbls not comparable with SCIP |")
