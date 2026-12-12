"""Tests for the MIPfeas Primal Integral scorer."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from typing import TYPE_CHECKING

import pytest

from benchmarks.common.primal_integral import (
    NO_SOLUTION_GAP,
    SIGN_FLIP_GAP,
    primal_gap,
    primal_integral,
    shifted_geometric_mean,
)
from benchmarks.mipfeas.primal_integral import (
    ENGINES,
    FULL_ROSTER_SIZE,
    HeldOut,
    Scored,
    check_uniform_configuration,
    cpsat_at_defaults,
    held_out_problems,
    main,
    read_held_out,
    read_roster,
    render_report,
    run_record_section,
    score_instance,
    script_integral,
    script_penalty,
    summarize,
    versions_line,
    write_comparison,
)
from benchmarks.mipfeas.run_benchmark import DEFAULT_INSTANCE_DIR

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


#: The verdict a run since #138 writes for a solution the independent checker
#: accepted. Feasible results in these tests carry it unless they say otherwise.
_PASSING: dict[str, object] = {
    "verdict": "pass",
    "reason": "",
    "marginal": False,
    "tolerances": {"row_absolute": 1e-06},
}


@pytest.mark.parametrize(
    ("incumbent", "reference", "gap"),
    [
        (100.0, 100.0, 0.0),
        (None, 100.0, NO_SOLUTION_GAP),
        (5.0, -3.0, SIGN_FLIP_GAP),
        (-5.0, 3.0, SIGN_FLIP_GAP),
        # Without the near-zero rule this would score 1.0 (a 100% relative gap) for
        # what is numerically the same answer.
        (1e-9, 0.0, 0.0),
        # |200 - 100| / max(200, 100)
        (200.0, 100.0, 0.5),
        (5.0, 0.0, 1.0),
    ],
    ids=[
        "at-the-reference",
        "no-solution",
        "sign-change",
        "sign-change-other-way",
        "both-near-zero",
        "larger-magnitude",
        "zero-reference",
    ],
)
def test_primal_gap(incumbent: float | None, reference: float, gap: float) -> None:
    assert primal_gap(incumbent, reference) == pytest.approx(gap)


@pytest.mark.parametrize(
    ("incumbent", "reference", "penalty"),
    [
        (None, 100.0, 2.0),
        (200.0, 100.0, 0.5),
        # Both below 1: the floor of 1 in the denominator makes the gap absolute.
        (0.05, 0.0268, 0.0232),
        (-0.1453295202641222, -0.1697235270583, 0.024394),
        (0.5, 0.0, 0.5),
        (5.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        # Six decimals: 4e-7 off is at the reference on either side, 8e-7 is 1e-6 above.
        (1.0000004, 1.0, 0.0),
        (0.9999996, 1.0, 0.0),
        (1.0000008, 1.0, 1e-6),
        # Better than the reference by more than the rounding: the run scores 2.
        (0.999999, 1.0, 2.0),
        (99.0, 100.0, 2.0),
        # Opposite signs: 1 above a negative reference, 2 below a positive one.
        (5.0, -3.0, 1.0),
        (-5.0, 3.0, 2.0),
        # The script has no near-zero rule, so its sign rule holds here too.
        (1e-9, -1e-9, 1.0),
    ],
)
def test_script_penalty_is_create_primalintegral_pys(
    incumbent: float | None, reference: float, penalty: float
) -> None:
    """Source: `calculate_primal_integral` in `create_primalintegral.py`, MIPfeas's
    results archive of 2026-11-23 (#506); the values are its `gamma`, and 2 where it
    returns 2 for the run."""
    value = script_penalty(incumbent, reference)
    assert value == pytest.approx(penalty, abs=1e-12)
    assert math.copysign(1.0, value) == 1.0  # -0.0 would print as "-0"


def test_script_integral_averages_the_scripts_penalty() -> None:
    trace = [(10.0, 0.5268), (40.0, 0.0268)]
    assert script_integral(trace, 0.0268, 60.0) == pytest.approx((2.0 * 10 + 0.5 * 30) / 60)


@pytest.mark.parametrize("better_at", [10.0, 90.0], ids=["in-the-budget", "past-the-budget"])
def test_script_integral_scores_a_run_better_than_the_reference_2(better_at: float) -> None:
    # The script returns 2 for the whole run, however good its incumbents before.
    assert script_integral([(0.0, 100.0), (better_at, 99.0)], 100.0, 60.0) == NO_SOLUTION_GAP


def test_score_instance_scores_with_the_scripts_penalty(tmp_path: Path) -> None:
    record: dict[str, object] = {"status": "feasible", "objective": 0.05}
    _write_result(tmp_path, "cbls", "inst", record, trace=[(30.0, 0.05)])
    scored = _score(tmp_path, reference=0.0268)
    assert scored.final_gap == pytest.approx(0.0232)
    assert scored.primal_integral == pytest.approx((2.0 * 30 + 0.0232 * 30) / 60)


def test_score_instance_flags_a_run_better_than_a_proven_optimum_and_scores_it_2(
    tmp_path: Path,
) -> None:
    record: dict[str, object] = {"status": "feasible", "objective": 99.0}
    _write_result(tmp_path, "cbls", "inst", record, trace=[(0.0, 99.0)])
    scored = _score(tmp_path)
    assert scored.below_reference
    assert (scored.final_gap, scored.primal_integral) == (NO_SOLUTION_GAP, NO_SOLUTION_GAP)


@pytest.mark.parametrize(
    ("traced", "final"),
    [(99.0, 99.0), (99.0, 100.0), (100.0, 99.0)],
    ids=["both", "only-in-the-trace", "only-the-final-objective"],
)
def test_the_table_says_why_a_run_better_than_the_reference_scores_2(
    tmp_path: Path, traced: float, final: float
) -> None:
    # A best-known reference raises no below_reference flag, so the cell is all there is.
    # CP-SAT's trace comes from its log and its objective from the result: they can differ.
    record: dict[str, object] = {"status": "feasible", "objective": final}
    _write_result(tmp_path, "cbls", "inst", record, trace=[(0.0, traced)])
    scored = _score(tmp_path, kind="best")
    assert not scored.below_reference
    out = tmp_path / "comparison.csv"
    write_comparison(out, [scored], [summarize([scored], "cbls")], 60.0, tmp_path / "roster.csv")
    with out.open(newline="") as fh:
        (row,) = csv.DictReader(line for line in fh if not line.startswith("#"))
    assert row["primal_integral"] == "2"
    assert row["failure_reason"] == "better than the reference: the run scores 2"


@pytest.mark.parametrize(
    ("trace", "reference", "budget", "integral"),
    [
        ([(0.0, 10.0)], 10.0, 60.0, 0.0),
        ([], 10.0, 60.0, NO_SOLUTION_GAP),
        # No incumbent for the first 30s of 60, then the optimum: 2 * (30/60) = 1.0.
        ([(30.0, 10.0)], 10.0, 60.0, 1.0),
        # 2.0 for 10s with no solution, 0.5 for 30s at 200, 0.0 for 20s at 100.
        ([(10.0, 200.0), (40.0, 100.0)], 100.0, 60.0, (2.0 * 10 + 0.5 * 30) / 60),
        # A solution at t=0 that is never improved: constant gap over the budget.
        ([(0.0, 200.0)], 100.0, 60.0, 0.5),
        # A solution logged after the deadline cannot retroactively improve the score.
        ([(90.0, 100.0)], 100.0, 60.0, NO_SOLUTION_GAP),
        ([(5.0, -50.0)], 100.0, 60.0, (2.0 * 5 + SIGN_FLIP_GAP * 55) / 60),
    ],
    ids=[
        "immediate-optimum",
        "no-solution",
        "two-until-the-first-solution",
        "step-function",
        "last-incumbent-held-to-the-budget",
        "entries-past-the-budget-clamped",
        "sign-flip",
    ],
)
def test_primal_integral(
    trace: list[tuple[float, float]], reference: float, budget: float, integral: float
) -> None:
    value = primal_integral(trace, reference=reference, budget=budget)
    assert value == pytest.approx(integral)
    assert 0.0 <= value <= 2.0


@pytest.mark.parametrize(
    ("trace", "equivalent", "budget"),
    [
        ([(40.0, 100.0), (10.0, 200.0)], [(10.0, 200.0), (40.0, 100.0)], 60.0),
        # CP-SAT logs to 0.01s and reports bursts of improvements inside one tick.
        # A plain tuple sort would apply the worst of the burst last and hold it.
        ([(10.0, 200.0), (10.0, 100.0)], [(10.0, 100.0)], 20.0),
    ],
    ids=["out-of-order-trace-sorted", "best-of-a-burst-held"],
)
def test_primal_integral_reads_a_trace_as_the_incumbent_it_describes(
    trace: list[tuple[float, float]], equivalent: list[tuple[float, float]], budget: float
) -> None:
    assert primal_integral(trace, 100.0, budget) == pytest.approx(
        primal_integral(equivalent, 100.0, budget)
    )


def test_primal_integral_rejects_a_nonpositive_budget() -> None:
    with pytest.raises(ValueError, match="budget must be positive"):
        primal_integral([(1.0, 1.0)], reference=1.0, budget=0.0)


def test_shifted_geometric_mean() -> None:
    # An instance solved immediately (PI = 0) must not collapse the mean to zero.
    assert shifted_geometric_mean([0.0, 1.0]) > 0.0
    assert shifted_geometric_mean([0.5, 0.5, 0.5]) == pytest.approx(0.5)


def _write_result(
    directory: Path,
    engine: str,
    instance: str,
    record: dict[str, object],
    trace: list[tuple[float, float]] | None = None,
    verification: dict[str, object] | None = _PASSING,
) -> None:
    """Write one job's outputs.

    A feasible result gets a passing verdict by default, because that is what a
    run since #138 produces and what the rest of these tests are about. Pass
    `verification=None` for a row nobody checked, or a dict for any other verdict.
    """
    engine_dir = directory / engine
    engine_dir.mkdir(parents=True, exist_ok=True)
    (engine_dir / f"{instance}.json").write_text(json.dumps(record))
    if trace is not None:
        lines = ["time_seconds,objective"] + [f"{t},{o}" for t, o in trace]
        (engine_dir / f"{instance}.trace.csv").write_text("\n".join(lines) + "\n")
    if verification is not None and record.get("status") == "feasible":
        (engine_dir / f"{instance}.verify.json").write_text(json.dumps(verification))


def _score(
    directory: Path,
    instance: str = "inst",
    *,
    engine: str = "cbls",
    reference: float = 100.0,
    kind: str = "opt",
    budget: float = 60.0,
    require: bool = True,
) -> Scored:
    return score_instance(
        instance, engine, reference, kind, directory, budget, require_verification=require
    )


def test_score_instance_reads_a_result_and_its_trace(tmp_path: Path) -> None:
    _write_result(
        tmp_path,
        "cbls",
        "inst",
        {"status": "feasible", "objective": 200.0, "wall_seconds": 60.0, "commit_sha": "abc1234"},
        trace=[(30.0, 200.0)],
    )
    scored = _score(tmp_path)
    assert scored.status == "feasible"
    assert scored.final_gap == pytest.approx(0.5)
    # 2.0 for the first 30s, then 0.5 for the rest.
    assert scored.primal_integral == pytest.approx((2.0 * 30 + 0.5 * 30) / 60)
    assert scored.provenance == "abc1234"


def test_score_instance_without_a_result_is_not_run(tmp_path: Path) -> None:
    scored = _score(tmp_path, "absent")
    assert scored.status == "not_run"
    assert math.isnan(scored.primal_integral)


def test_score_instance_falls_back_to_the_final_objective_without_a_trace(tmp_path: Path) -> None:
    _write_result(
        tmp_path,
        "cpsat",
        "inst",
        {"status": "feasible", "objective": 100.0, "ortools_version": "9.15"},
    )
    scored = _score(tmp_path, engine="cpsat")
    # The solution is credited at the buzzer, so the gap is 2 for the whole budget.
    assert scored.primal_integral == pytest.approx(NO_SOLUTION_GAP)
    assert scored.provenance == "9.15"


def test_score_instance_ignores_a_trace_when_the_run_found_nothing(tmp_path: Path) -> None:
    # A stale trace from an earlier run must not score an infeasible result.
    _write_result(
        tmp_path, "cbls", "inst", {"status": "no_solution", "objective": None}, trace=[(1.0, 100.0)]
    )
    assert _score(tmp_path).primal_integral == NO_SOLUTION_GAP


def _other_budget(directory: Path) -> None:
    # The driver resumes on file existence and defaults to one results directory
    # whatever the budget, so a 60s smoke run and a 600s run land on top of each
    # other. Holding a 60s incumbent over 600s would score better than the run
    # earned -- beside a result that was produced at the budget being scored.
    for name, budget in (("inst", 60.0), ("long", 600.0)):
        record = {"status": "feasible", "objective": 100.0, "budget_seconds": budget}
        _write_result(directory, "cbls", name, record, trace=[(1.0, 100.0)])


def _truncated(directory: Path) -> None:
    (directory / "cbls").mkdir(parents=True)
    (directory / "cbls" / "inst.json").write_text('{"status": "feasi')


def _non_finite_trace(directory: Path) -> None:
    # One NaN would otherwise turn the geometric mean, the arithmetic mean and the
    # median all into NaN, with no warning anywhere.
    record = {"status": "feasible", "objective": 100.0}
    _write_result(directory, "cbls", "inst", record, trace=[(1.0, float("nan"))])


@pytest.mark.parametrize(
    ("setup", "match"),
    [
        (_other_budget, "60.0s budget but is being scored at 600"),
        (_truncated, "not valid JSON"),
        (_non_finite_trace, "non-finite"),
    ],
    ids=["another-budget", "truncated-result", "non-finite-trace"],
)
def test_score_instance_refuses_a_result_it_cannot_score_honestly(
    tmp_path: Path, setup: Callable[[Path], None], match: str
) -> None:
    setup(tmp_path)
    budget = 600.0 if setup is _other_budget else 60.0
    if setup is _other_budget:
        assert _score(tmp_path, "long", budget=budget).status == "feasible"
    with pytest.raises(ValueError, match=match):
        _score(tmp_path, budget=budget)


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        # #170: a portfolio absorbs a worker that dies inside the solve and returns
        # the survivors' result, so `threads` alone overstates what ran.
        ({"threads": 8, "workers_completed": 3}, "only 3 portfolio workers completed"),
        ({"threads": 8, "workers_completed": 8}, None),
        # A multi-threaded row from before the count cannot show it lost nothing.
        ({"threads": 8}, "no workers_completed count"),
        # One worker cannot be lost without the solve throwing (a solve_error row),
        # so a single-threaded row without the count is still a measurement.
        ({"threads": 1}, None),
        ({"threads": 1, "workers_completed": 1}, None),
    ],
    ids=["lost-workers", "all-workers", "multi-thread-uncounted", "single-thread", "one-of-one"],
)
def test_score_instance_refuses_a_row_that_lost_portfolio_workers(
    tmp_path: Path, extra: dict[str, object], match: str | None
) -> None:
    record = {"status": "feasible", "objective": 100.0, "wall_seconds": 60.0, **extra}
    _write_result(tmp_path, "cbls", "inst", record, trace=[(1.0, 100.0)])
    if match is None:
        assert _score(tmp_path).status == "feasible"
    else:
        with pytest.raises(ValueError, match=match):
            _score(tmp_path)


@pytest.mark.parametrize(
    ("records", "verdicts", "match"),
    [
        # The budget guard catches only the budget. Novelty Jump and the bound clamp
        # are CLI flags measured to move the aggregate, and the driver resumes on
        # file existence alone -- so two invocations into one results directory
        # would average two configurations into a single table.
        ({"compound_moves": True}, {"compound_moves": False}, "span 2 configurations"),
        ({"compound_moves": True}, {"compound_moves": True}, None),
        # The same hazard one layer down: verdicts reached under different
        # thresholds are two different claims and the table states only one.
        (
            {"tolerances": {"row_absolute": 1e-6}},
            {"tolerances": {"row_absolute": 1e-4}},
            "2 tolerance sets",
        ),
    ],
    ids=["two-configurations", "one-configuration", "two-tolerance-sets"],
)
def test_scoring_refuses_a_table_that_mixes_two_claims(
    tmp_path: Path, records: dict[str, object], verdicts: dict[str, object], match: str | None
) -> None:
    for instance, extra in (("a", records), ("b", verdicts)):
        tolerances = "tolerances" in extra
        _write_result(
            tmp_path,
            "cbls",
            instance,
            {"status": "feasible", "objective": 100.0, **({} if tolerances else extra)},
            trace=[(1.0, 100.0)],
            verification={**_PASSING, **extra} if tolerances else _PASSING,
        )
    rows = [_score(tmp_path, name) for name in ("a", "b")]
    if match is None:
        check_uniform_configuration(rows)  # must not raise
    else:
        with pytest.raises(ValueError, match=match):
            check_uniform_configuration(rows)


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        # One thread: no pool, so a pre-#179 row IS the default arm.
        ({"threads": 1}, {"threads": 1, "share_objective_bound": True}, None),
        # A portfolio: which arm the old row matches is what the key records, so
        # the mix is refused rather than guessed.
        ({"threads": 4}, {"threads": 4, "share_objective_bound": True}, "span 2 configurations"),
        # And the two arms themselves never share a table.
        (
            {"threads": 4, "share_objective_bound": False},
            {"threads": 4, "share_objective_bound": True},
            "span 2 configurations",
        ),
    ],
    ids=["one-thread-back-filled", "portfolio-refused", "two-arms-refused"],
)
def test_a_row_without_the_shared_bound_key_scores_only_where_it_is_equivalent(
    tmp_path: Path, old: dict[str, object], new: dict[str, object], match: str | None
) -> None:
    """#179 added `share_objective_bound` to the config key. A results directory
    holding rows from before it must still score at one thread, and must not at
    a portfolio, where the old row's arm is not recorded."""
    for instance, extra in (("a", old), ("b", new)):
        _write_result(
            tmp_path,
            "cbls",
            instance,
            {"status": "feasible", "objective": 100.0, **extra},
            trace=[(1.0, 100.0)],
        )
    rows = [_score(tmp_path, name) for name in ("a", "b")]
    if match is None:
        check_uniform_configuration(rows)  # must not raise
    else:
        with pytest.raises(ValueError, match=match):
            check_uniform_configuration(rows)


@pytest.mark.parametrize(
    ("key", "off_value", "on_value"),
    [
        ("objective_tie_break", False, True),
        # #267's tunable knobs: "off" is the value every row before them ran.
        ("lns", True, False),
        ("lns_interval", 3, 5),
        ("novelty_prob", 0.5, 0.2),
        ("unproductive_iters", 300, 0),
        ("perturbation_period", 100, 50),
    ],
    ids=[
        "objective_tie_break",
        "lns",
        "lns_interval",
        "novelty_prob",
        "unproductive_iters",
        "perturbation_period",
    ],
)
@pytest.mark.parametrize(
    ("on", "match"),
    # Before the flag (#218, #267) every CBLS row ran its off arm.
    [(False, None), (True, "span 2 configurations")],
    ids=["old-row-is-the-off-arm", "on-arm-refused"],
)
def test_a_row_without_an_opt_in_engine_key_is_the_off_arm(
    tmp_path: Path, key: str, off_value: object, on_value: object, on: bool, match: str | None
) -> None:
    old: dict[str, object] = {"compound_moves": True}
    new: dict[str, object] = {"compound_moves": True, key: on_value if on else off_value}
    for instance, extra in (("a", old), ("b", new)):
        _write_result(
            tmp_path,
            "cbls",
            instance,
            {"status": "feasible", "objective": 100.0, **extra},
            trace=[(1.0, 100.0)],
        )
    rows = [_score(tmp_path, name) for name in ("a", "b")]
    if match is None:
        check_uniform_configuration(rows)  # must not raise
    else:
        with pytest.raises(ValueError, match=match):
            check_uniform_configuration(rows)


def test_summarize_excludes_not_run_instances_from_the_aggregates(tmp_path: Path) -> None:
    _write_result(
        tmp_path, "cbls", "solved", {"status": "feasible", "objective": 100.0}, trace=[(0.0, 100.0)]
    )
    summary = summarize([_score(tmp_path, "solved"), _score(tmp_path, "absent")], "cbls")
    assert summary.scored == 1
    assert summary.not_run == 1
    assert summary.feasible == 1
    assert summary.matched_reference == 1
    assert summary.arithmetic_mean == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        # They are what a reader uses to check both engines saw the same program, so
        # a silent None here would publish an unfalsifiable comparison.
        (
            {"n_unbounded_columns": 40, "n_clamped_bounds": 7, "n_bounds_tightened": 33},
            (40, 7, 33),
        ),
        # A result written before #120 carries none of the keys and must still score.
        ({}, (None, None, None)),
    ],
    ids=["carried", "predating-bound-propagation"],
)
def test_scored_carries_the_bound_propagation_columns(
    tmp_path: Path, counts: dict[str, object], expected: tuple[int | None, ...]
) -> None:
    _write_result(tmp_path, "cbls", "inst", {"status": "feasible", "objective": 10.0, **counts})
    scored = _score(tmp_path, reference=10.0)
    assert scored.status == "feasible"
    assert (scored.n_unbounded_columns, scored.n_clamped_bounds, scored.n_bounds_tightened) == (
        expected
    )


# ---------------------------------------------------------------------------
# Verification (#138): a row nobody could check publishes nothing.


def _rejected(reason: str = "row_violation") -> dict[str, object]:
    return {"verdict": "fail", "reason": reason, "marginal": False, "tolerances": {}}


#: `expected` value meaning "a NaN": the derived number was withheld.
NAN = "nan"


@pytest.mark.parametrize(
    ("record", "verification", "kind", "require", "expected", "summary"),
    [
        (
            {"status": "feasible", "objective": 110.0},
            _rejected(),
            "opt",
            True,
            {
                "verification": "fail",
                "verification_reason": "row_violation",
                "withheld": True,
                "objective": None,
                # And no derived score either: not the gap, not the Primal Integral.
                "final_gap": NAN,
                "primal_integral": NAN,
            },
            {"verification_failed": 1},
        ),
        # `below_reference` is a defect flag, not a published number, and a solution
        # the checker rejected is the likeliest place for one. Dropping it with the
        # objective would blind the cheapest gate the benchmark has (232 of the 233
        # references are proven optima) on exactly the rows that need it.
        (
            {"status": "feasible", "objective": 90.0},
            _rejected(),
            "opt",
            True,
            {"withheld": True, "objective": None, "below_reference": True},
            {"below_reference": 1},
        ),
        # primal_gap takes an absolute value, so an objective below a proven optimum
        # scores as an ordinary positive gap. It is a bug signal and must not
        # publish silently ...
        (
            {"status": "feasible", "objective": 90.0},
            _PASSING,
            "opt",
            True,
            {"withheld": False, "below_reference": True},
            {"below_reference": 1},
        ),
        # ... but only `opt` references are proofs. Beating a best-known value is a
        # real result.
        (
            {"status": "feasible", "objective": 90.0},
            _PASSING,
            "best",
            True,
            {"below_reference": False},
            {"below_reference": 0},
        ),
        # Acceptance criterion of #138: every row reported feasible carries an
        # independent verdict. Only a default-on rule can guarantee that.
        (
            {"status": "feasible", "objective": 100.0},
            None,
            "opt",
            True,
            {"verification": "unverified", "withheld": True, "objective": None},
            {"unverified": 1},
        ),
        # The escape hatch for a results directory filled before #138. It relaxes
        # "nobody checked", never "checked and rejected", and the row is still
        # counted: a counter keyed on `withheld`, which this turns off, would report
        # none of the unchecked numbers this mode publishes.
        (
            {"status": "feasible", "objective": 100.0},
            None,
            "opt",
            False,
            {"withheld": False, "objective": 100.0, "primal_integral": 0.0},
            {"unverified": 1},
        ),
        (
            {"status": "feasible", "objective": 100.0},
            _rejected(),
            "opt",
            False,
            {"withheld": True, "objective": None},
            {"verification_failed": 1},
        ),
        # `error` is "could not check", not "checked and fine", so it withholds like
        # a failure -- and is counted apart from one, since it is a harness fault.
        (
            {"status": "feasible", "objective": 100.0},
            {"verdict": "error", "reason": "missing_solution_file", "marginal": False},
            "opt",
            True,
            {"withheld": True, "verification_reason": "missing_solution_file"},
            {"verification_failed": 0, "unverified": 1},
        ),
        # "Just inside the tolerance" is a signal to look, never a reason to withhold.
        (
            {"status": "feasible", "objective": 100.0},
            {"verdict": "pass", "reason": "", "marginal": True, "tolerances": {}},
            "opt",
            True,
            {"withheld": False, "verification_marginal": True, "objective": 100.0},
            {"verification_marginal": 1},
        ),
        # Nothing to verify about a run with no solution, and its objective is
        # already absent -- so the requirement must not make it a second failure
        # mode, nor read as a row nobody verified to a counter grouping on it.
        (
            {"status": "no_solution", "objective": None},
            None,
            "opt",
            True,
            {
                "withheld": False,
                "primal_integral": NO_SOLUTION_GAP,
                "verification": "not_applicable",
            },
            {"unverified": 0},
        ),
        # The search found a point and only the dump failed. Scoring it 2.0 would
        # publish a derived number for a row nothing could check -- and charge a
        # disk error to the search.
        (
            {"status": "solution_write_error", "objective": None, "message": "disk full"},
            None,
            "opt",
            True,
            {"withheld": True, "primal_integral": NAN},
            {"unverified": 1},
        ),
    ],
    ids=[
        "rejected",
        "rejected-below-proven-optimum",
        "below-proven-optimum",
        "below-best-known",
        "no-verdict",
        "allow-unverified",
        "allow-unverified-rejected",
        "checker-error",
        "marginal-pass",
        "found-nothing",
        "solution-write-error",
    ],
)
def test_a_row_publishes_only_what_its_verdict_allows(
    tmp_path: Path,
    record: dict[str, object],
    verification: dict[str, object] | None,
    kind: str,
    require: bool,
    expected: dict[str, object],
    summary: dict[str, int],
) -> None:
    objective = record["objective"]
    trace = [(0.0, objective)] if isinstance(objective, float) else None
    _write_result(tmp_path, "cbls", "inst", record, trace=trace, verification=verification)
    scored = _score(tmp_path, kind=kind, require=require)

    for field, value in expected.items():
        actual = getattr(scored, field)
        if value == NAN:
            assert math.isnan(actual), field
        elif isinstance(value, float):
            assert actual == pytest.approx(value), field
        else:
            assert actual == value, field
    counts = summarize([scored], "cbls")
    for field, count in summary.items():
        assert getattr(counts, field) == count, field


def test_a_rejected_row_is_excluded_from_the_aggregates_not_scored_two(tmp_path: Path) -> None:
    # Scoring it 2.0 would be publishing a derived number of its own -- and a
    # wrong one: the run did find a point, it was rejected.
    for instance, verification in (("good", _PASSING), ("bad", _rejected())):
        record = {"status": "feasible", "objective": 100.0}
        _write_result(
            tmp_path, "cbls", instance, record, trace=[(0.0, 100.0)], verification=verification
        )
    summary = summarize([_score(tmp_path, name) for name in ("good", "bad")], "cbls")

    assert summary.scored == 1
    assert summary.feasible == 1
    assert summary.verification_failed == 1
    assert summary.arithmetic_mean == pytest.approx(0.0)


# --- the table ----------------------------------------------------------------


def _table(
    tmp_path: Path, scored: Scored, summaries: bool = True, budget: float = 60.0
) -> tuple[str, list[str], list[str]]:
    """Write `scored` as a comparison table: its text, its header and its one row."""
    out = tmp_path / "comparison.csv"
    summary = [summarize([scored], "cbls")] if summaries else []
    write_comparison(out, [scored], summary, budget, tmp_path / "r.csv")
    text = out.read_text()
    rows = [r for r in csv.reader(text.splitlines()) if r and not r[0].startswith("#")]
    return text, rows[0], rows[1]


def test_a_write_that_dies_leaves_the_previous_table_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`open(path, "w")` truncates before a single row is written.

    CLAUDE.md's rule for a published table: a job killed mid-write must not
    replace it with a header and nothing else, at exit 0, so it is written to a
    temp path and renamed. The kill lands at the last instant (the new table fully
    written beside the old) because a direct write has destroyed the old one by
    then, and an earlier kill cannot tell the two apart.
    """
    _write_result(tmp_path, "cbls", "inst", {"status": "feasible", "objective": 10.0})
    scored = _score(tmp_path, reference=10.0)
    out = tmp_path / "comparison.csv"
    out.write_text("the published table\n")

    def die(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", die)
    with pytest.raises(KeyboardInterrupt):
        write_comparison(out, [scored], [], 60.0, tmp_path / "roster.csv")

    assert out.read_text() == "the published table\n"


@pytest.mark.parametrize(
    ("record", "verification", "require", "cells", "said", "not_said"),
    [
        # write_comparison builds its header and rows as two parallel lists, and
        # #120's two mid-list entries are the most misalignment-prone edit it
        # admits. Tolerances are read back
        # off the verdicts, not restated in the scorer: a table has to quote the
        # thresholds its own rows were judged by. A fully verified table carries no
        # --allow-unverified banner.
        (
            {"status": "feasible", "objective": 10.0, "n_unbounded_columns": 40},
            _PASSING,
            True,
            {
                "n_unbounded_columns": "40",
                "n_bounds_tightened": "",
                "verification": "pass",
                "verification_reason": "",
            },
            "row_absolute=1e-06",
            "--allow-unverified",
        ),
        (
            {"status": "feasible", "objective": 10.0},
            _rejected("integrality_violation"),
            True,
            {
                "objective": "",
                "primal_integral": "nan",
                "verification_reason": "integrality_violation",
            },
            None,
            None,
        ),
        # The "Verified:" note is unconditional, so --allow-unverified would
        # otherwise produce a table asserting the one thing that is not true of it,
        # with the evidence only in a per-row column.
        (
            {"status": "feasible", "objective": 10.0},
            None,
            False,
            {},
            "SCORED WITH --allow-unverified",
            None,
        ),
    ],
    ids=["aligned-verified-row", "withheld-row", "published-unverified-row"],
)
def test_the_table_says_what_its_rows_are(
    tmp_path: Path,
    record: dict[str, object],
    verification: dict[str, object] | None,
    require: bool,
    cells: dict[str, str],
    said: str | None,
    not_said: str | None,
) -> None:
    _write_result(tmp_path, "cbls", "inst", record, trace=[(0.0, 10.0)], verification=verification)
    text, header, row = _table(tmp_path, _score(tmp_path, reference=10.0, require=require))

    assert len(row) == len(header)
    for column, value in cells.items():
        assert row[header.index(column)] == value, column
    assert said is None or said in text
    assert not_said is None or not_said not in text
    if not require:
        assert "1 feasible row(s) are published with no independent" in text


def _full_roster_rows(scored: Scored) -> list[Scored]:
    """One copy of `scored` per instance-solver pair of a full roster.

    `write_comparison` derives the instance count as `len(rows) // len(summaries)`,
    so the roster size is all that distinguishes a full table from a partial one —
    the rows themselves need not be distinct. Both engines are present because the
    divisor is the summary count: a one-engine table would only reach the full
    roster by also being passed no summaries, which is not a shape the scorer ever
    produces.
    """
    return [scored._replace(engine=engine) for engine in ENGINES for _ in range(FULL_ROSTER_SIZE)]


def test_full_roster_table_at_any_budget_is_not_a_wiring_check(tmp_path: Path) -> None:
    # #126: the budget used to be gated against a hardcoded 600s constant, so a
    # full-roster run at any other budget was stamped "not a publishable result".
    # A short budget is a legitimate scoring choice; only a short *roster* is a
    # wiring check.
    _write_result(tmp_path, "cbls", "inst", {"status": "feasible", "objective": 10.0})
    rows = _full_roster_rows(_score(tmp_path, reference=10.0))
    summaries = [summarize(rows, engine) for engine in ENGINES]
    out = tmp_path / "comparison.csv"
    write_comparison(out, rows, summaries, 60.0, tmp_path / "roster.csv")

    text = out.read_text()
    assert "WIRING CHECK" not in text
    assert "INCOMPLETE RUN" not in text
    # The table states the budget it was scored at, rather than being validated
    # against a constant that lives in the scorer. Matched in full: "60" alone is
    # also a substring of "600.0s", so a containment check would go green on a
    # scorer that went back to printing the retired hardcoded budget.
    budget_line = next(line for line in text.splitlines() if line.startswith("# Budget:"))
    assert budget_line.startswith("# Budget:  60.0s per instance-solver pair")
    assert "scored at" in budget_line


@pytest.mark.parametrize("budget", [60.0, 600.0], ids=["short", "retired-publishable"])
def test_partial_roster_table_is_still_banner_stamped(tmp_path: Path, budget: float) -> None:
    # Fewer than FULL_ROSTER_SIZE instances is a wiring check at any budget --
    # including the 600s one #126 retired as the only publishable budget.
    _write_result(tmp_path, "cbls", "inst", {"status": "feasible", "objective": 10.0})
    scored = _score(tmp_path, reference=10.0, budget=budget)
    text, _, _ = _table(tmp_path, scored, summaries=False, budget=budget)

    assert "*** WIRING CHECK, NOT A PUBLISHABLE RESULT ***" in text
    # Pinned as a phrase, not a bare "233": that also appears in objectives, column
    # counts and peak RSS, so a substring search for the number proves nothing.
    assert f"is {FULL_ROSTER_SIZE} instances" in text
    assert "this table used 1" in text


@pytest.mark.parametrize(
    ("held", "held_out_label"),
    [
        ([f"t{k}" for k in range(22)], True),
        ([f"t{k}" for k in range(21)], False),
        ([*(f"t{k}" for k in range(21)), "i0"], False),
    ],
    ids=["completes-the-roster", "falls-short", "names-a-scored-instance"],
)
def test_held_out_roster_is_labelled_only_when_it_completes_the_full_one(
    tmp_path: Path, held: list[str], held_out_label: bool
) -> None:
    # #255 reports 211 instances and leaves out the 22 it tuned on. That table is
    # not a wiring check; one whose held-out list does not make up the difference
    # still is, in the CSV header and in the report alike. Nor is one whose count
    # adds up but whose list names an instance the table scored: "no scored
    # instance was used for tuning" would be false of it.
    _write_result(tmp_path, "cbls", "inst", {"status": "feasible", "objective": 10.0})
    scored = _score(tmp_path, reference=10.0)
    rows = [
        scored._replace(instance=f"i{k}", engine=engine)
        for engine in ENGINES
        for k in range(FULL_ROSTER_SIZE - 22)
    ]
    summaries = [summarize(rows, engine) for engine in ENGINES]
    held_out = HeldOut(tmp_path / "tuned.txt", tuple(held))
    out = tmp_path / "comparison.csv"
    write_comparison(out, rows, summaries, 60.0, tmp_path / "r.csv", held_out)
    table = out.read_text()
    report = render_report(rows, summaries, 60.0, tmp_path / "r.csv", out, held_out=held_out)

    # The roster line names the file it read, so its count must be true of that
    # file: r.csv has the full roster, the table scored it minus the tuned list.
    roster_line = "r.csv minus tuned.txt (211 of 233 instances)" if held_out_label else "r.csv (211"
    for text in (table, report):
        assert ("WIRING CHECK" in text) is not held_out_label
        assert ("tuned.txt" in text) is held_out_label
        assert roster_line in text.replace("`", "")
    assert ("# HELD-OUT ROSTER: 211 of the 233" in table) is held_out_label
    assert ("**Held-out roster.** 211 of the 233" in report) is held_out_label
    assert ("t21" in report) is held_out_label


_FULL = [f"i{k}" for k in range(FULL_ROSTER_SIZE)]


@pytest.mark.parametrize(
    ("roster", "held", "complaint"),
    [
        (_FULL, [], "names no instance"),
        (_FULL[:-1], ["i0"], "the roster has 232"),
        (_FULL, ["i0", "elsewhere"], "outside the roster: elsewhere"),
    ],
    ids=["empty-list", "short-roster", "name-outside-the-roster"],
)
def test_held_out_list_must_be_drawn_from_the_full_roster(
    tmp_path: Path, roster: list[str], held: list[str], complaint: str
) -> None:
    problems = held_out_problems(roster, HeldOut(tmp_path / "h.txt", tuple(held)))
    assert len(problems) == 1
    assert complaint in problems[0]


def test_scoring_with_held_out_drops_those_instances_from_the_full_roster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The scored set is derived, not supplied: a hand-made complement roster could
    # swap in instances from outside MIPfeas and keep the count.
    roster = tmp_path / "roster.csv"
    roster.write_text(
        "instance,reference_value,reference_kind\n" + "".join(f"{name},1.0,opt\n" for name in _FULL)
    )
    held = tmp_path / "tuned.txt"
    held.write_text("# tuned on\ni0\ni1\n")
    out = tmp_path / "comparison.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "primal_integral.py",
            "--results-dir",
            str(tmp_path),
            "--roster",
            str(roster),
            "--budget",
            "60",
            "--out",
            str(out),
            "--held-out",
            str(held),
        ],
    )
    main()

    text = out.read_text()
    scored = {r[0] for r in csv.reader(text.splitlines()) if r and not r[0].startswith("#")}
    assert scored == {"instance", *_FULL[2:]}
    assert f"# HELD-OUT ROSTER: {FULL_ROSTER_SIZE - 2} of the {FULL_ROSTER_SIZE}" in text
    assert "WIRING CHECK" not in text


@pytest.mark.parametrize(
    ("size", "knob", "refused"),
    [
        (FULL_ROSTER_SIZE, {"lns_interval": 1}, True),
        (FULL_ROSTER_SIZE, {"fpr_prob": 0.5}, True),
        (FULL_ROSTER_SIZE, {"lns": False}, True),
        (FULL_ROSTER_SIZE, {"compound_moves": False}, True),
        (FULL_ROSTER_SIZE, {"propagate_bounds": False}, True),
        (FULL_ROSTER_SIZE, {"max_propagation_passes": 3}, True),
        (FULL_ROSTER_SIZE, {"inf_clamp": 1.0e9}, True),
        (FULL_ROSTER_SIZE, {"objective_tie_break": False}, True),
        (FULL_ROSTER_SIZE, {"objective_tie_break": None}, True),
        (FULL_ROSTER_SIZE, {"lns_interval": 3, "fpr_prob": 0.0}, False),
        (FULL_ROSTER_SIZE, {"inf_clamp": 10000000}, False),
        (FULL_ROSTER_SIZE - 1, {"lns_interval": 1}, False),
        (FULL_ROSTER_SIZE - 1, {"objective_tie_break": False}, False),
    ],
    ids=[
        "lns-interval",
        "fpr-prob",
        "lns-off",
        "compound-moves-off",
        "propagate-bounds-off",
        "propagation-passes",
        "inf-clamp",
        "tie-break-off",
        "tie-break-unrecorded",
        "defaults",
        "inf-clamp-as-int",
        "partial-roster",
        "partial-roster-tie-break-off",
    ],
)
def test_a_full_roster_table_from_a_non_default_arm_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    size: int,
    knob: dict[str, object],
    refused: bool,
) -> None:
    # The driver's guard reads only the roster's file name (#437): a copied roster
    # or a direct cbls_mipfeas run reaches the scorer with the knob in its rows.
    # A row carries cbls_mipfeas's engine flags at their defaults (#438); a knob
    # of None drops that key from the row.
    roster = tmp_path / "all.csv"
    roster.write_text(
        "instance,reference_value,reference_kind\n"
        + "".join(f"{name},1.0,opt\n" for name in _FULL[:size])
    )
    record: dict[str, object] = {"status": "no_solution", "objective": None}
    record.update(
        compound_moves=True,
        objective_tie_break=True,
        inf_clamp=1.0e7,
        propagate_bounds=True,
        max_propagation_passes=10,
    )
    record.update(knob)
    for key in [key for key, value in knob.items() if value is None]:
        del record[key]
    _write_result(tmp_path, "cbls", "i0", record)
    out = tmp_path / "comparison.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "primal_integral.py",
            "--results-dir",
            str(tmp_path),
            "--roster",
            str(roster),
            "--budget",
            "60",
            "--out",
            str(out),
        ],
    )
    if refused:
        with pytest.raises(SystemExit) as stop:
            main()
        assert stop.value.code == 2
        assert not out.exists()
        assert all(key in capsys.readouterr().err for key in knob)
    else:
        main()
        assert out.exists()


_DEFAULT_ARM: dict[str, object] = {
    "threads": 1,
    "compound_moves": True,
    "objective_tie_break": True,
    "fpr_prob": 0.0,
    "lns_repair_fpr": False,
}


@pytest.mark.parametrize(
    ("arm_tie_break", "completed_off", "refused"),
    [
        (True, {"objective_tie_break": False}, True),
        (True, {"compound_moves": False}, True),
        (True, None, False),
        (False, None, True),
    ],
    ids=["tie-break-off", "compound-moves-off", "only-killed-rows", "only-killed-tie-break-off"],
)
def test_a_killed_rows_default_arm_does_not_vouch_for_off_default_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arm_tie_break: bool,
    completed_off: dict[str, object] | None,
    refused: bool,
) -> None:
    # A killed row sorting first records the default arm; every completed row must
    # still be checked (#438). A killed row's arm names only some flags, so a table
    # of killed rows alone is not refused for the ones it leaves out, but its
    # tie-break, always recorded and dropped from the arm's cell when off, counts.
    roster = tmp_path / "all.csv"
    roster.write_text(
        "instance,reference_value,reference_kind\n" + "".join(f"{name},1.0,opt\n" for name in _FULL)
    )
    _write_result(
        tmp_path,
        "cbls",
        "i0",
        {
            "status": "killed",
            "objective": None,
            "message": "killed",
            "driver_arm": {**_DEFAULT_ARM, "objective_tie_break": arm_tie_break},
        },
    )
    if completed_off is not None:
        record: dict[str, object] = {
            "status": "no_solution",
            "objective": None,
            "threads": 1,
            "compound_moves": True,
            "objective_tie_break": True,
            "inf_clamp": 1.0e7,
            "propagate_bounds": True,
            "max_propagation_passes": 10,
        }
        record.update(completed_off)
        _write_result(tmp_path, "cbls", "i1", record)
    out = tmp_path / "comparison.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "primal_integral.py",
            "--results-dir",
            str(tmp_path),
            "--roster",
            str(roster),
            "--budget",
            "60",
            "--out",
            str(out),
        ],
    )
    if refused:
        with pytest.raises(SystemExit) as stop:
            main()
        assert stop.value.code == 2
        assert not out.exists()
        err = capsys.readouterr().err
        assert "engine knobs" in err
        assert all(key in err for key in completed_off or {})
    else:
        main()
        assert out.exists()


def test_held_out_file_skips_comments_and_refuses_repeats(tmp_path: Path) -> None:
    path = tmp_path / "h.txt"
    path.write_text("# header\nalpha\n\n  beta  # trailing note\n")
    assert read_held_out(path).names == ("alpha", "beta")
    path.write_text("alpha\nalpha\n")
    with pytest.raises(ValueError, match="repeats alpha"):
        read_held_out(path)


#: The roster instances #264's tune study fitted on (its screen and intermediate
#: sets), read off `benchmarks/tune/mipfeas.study.toml` before it went to git
#: history at 047f2d4c (#392). Frozen: the study will not run again.
TUNE_STUDY_ROSTER_INSTANCES = frozenset(
    {
        "enlight_hard",
        "markshare2",
        "gen-ip054",
        "gen-ip002",
        "pk1",
        "mas76",
        "neos5",
        "mad",
        "binkar10_1",
        "atlanta-ip",
        "neos-5114902-kasavu",
        "chromaticindex1024-7",
        "csched007",
        "fastxgemm-n2r6s0t2",
        "neos-3083819-nubu",
        "neos-4338804-snowy",
        "neos-4763324-toguru",
        "neos-957323",
        "rail02",
        "supportcase18",
        "traininstance2",
        "uct-subprob",
    }
)


def test_committed_tuned_list_is_the_tune_studys_roster_instances() -> None:
    # tuned.txt is what #255's reported table leaves out. It must name exactly the
    # roster instances the tune study fitted on, or a scored instance was used
    # for tuning while the table says none was.
    roster = [name for name, _, _ in read_roster(DEFAULT_INSTANCE_DIR / "roster.csv")]
    tuned = read_held_out(DEFAULT_INSTANCE_DIR / "tuned.txt")
    assert set(tuned.names) == TUNE_STUDY_ROSTER_INSTANCES
    assert held_out_problems(roster, tuned) == []


# --- #285: per-row threads, CPU and wall; CP-SAT at its defaults ------------


def _defaults_rows(
    tmp_path: Path, started: tuple[int | None, ...] = (32,), measured: bool = True
) -> list[Scored]:
    """One CBLS row and one CP-SAT-at-defaults row per entry of `started`."""
    rows = []
    for i, workers_started in enumerate(started):
        instance = f"inst{i}"
        driver = {"wall_seconds": 61.5, "cpu_seconds": 120.25, "cpu_wall_ratio": 1.955}
        cbls: dict[str, object] = {
            "status": "feasible",
            "objective": 100.0,
            "commit_sha": "abc1234",
            "threads": 4,
        }
        cpsat: dict[str, object] = {
            "status": "feasible",
            "objective": 100.0,
            "ortools_version": "9.15.6755",
            "workers": 0,
            "parameters": "log_search_progress:true",
        }
        if workers_started is not None:
            cpsat["workers_started"] = workers_started
        if measured:
            cbls["driver_measured"] = driver
            cpsat["driver_measured"] = {**driver, "cpu_wall_ratio": 30.0}
        _write_result(tmp_path, "cbls", instance, cbls, trace=[(1.0, 100.0)])
        _write_result(tmp_path, "cpsat", instance, cpsat, trace=[(1.0, 100.0)])
        rows += [_score(tmp_path, instance), _score(tmp_path, instance, engine="cpsat")]
    return rows


def _write_table(tmp_path: Path, rows: list[Scored]) -> tuple[str, list[dict[str, str]]]:
    out = tmp_path / "comparison.csv"
    write_comparison(out, rows, [summarize(rows, e) for e in ENGINES], 60.0, tmp_path / "r.csv")
    text = out.read_text()
    body = [line for line in text.splitlines() if not line.startswith("#")]
    return text, list(csv.DictReader(body))


def test_the_table_publishes_the_threads_cpu_and_wall_each_row_got(tmp_path: Path) -> None:
    _, table = _write_table(tmp_path, _defaults_rows(tmp_path))
    by_engine = {row["engine"]: row for row in table}

    assert by_engine["cbls"]["threads_used"] == "4"
    assert by_engine["cpsat"]["threads_used"] == "32"
    assert by_engine["cbls"]["driver_wall_seconds"] == "61.5000"
    assert by_engine["cbls"]["driver_cpu_seconds"] == "120.2500"
    assert by_engine["cbls"]["cpu_wall_ratio"] == "1.955"
    assert by_engine["cpsat"]["cpu_wall_ratio"] == "30.000"


def test_a_row_that_recorded_none_of_them_publishes_blanks(tmp_path: Path) -> None:
    _, table = _write_table(tmp_path, _defaults_rows(tmp_path, (None,), measured=False))
    cpsat = next(row for row in table if row["engine"] == "cpsat")

    cells = ("threads_used", "driver_wall_seconds", "driver_cpu_seconds", "cpu_wall_ratio")
    assert [cpsat[c] for c in cells] == ["", "", "", ""]


def test_a_defaults_table_says_what_cp_sat_ran_and_each_engines_version(tmp_path: Path) -> None:
    rows = _defaults_rows(tmp_path)
    text, _ = _write_table(tmp_path, rows)
    report = render_report(
        rows, [summarize(rows, e) for e in ENGINES], 60.0, tmp_path / "r.csv", tmp_path / "t.csv"
    )

    said = "CP-SAT at its default parameters (presolve on, 32 workers started)"
    for published in (text, report):
        assert said in published
        assert "fj + ls" not in published
        assert "CBLS commit abc1234; OR-Tools 9.15.6755" in published


def test_cp_sat_rows_that_started_different_worker_counts_are_refused(tmp_path: Path) -> None:
    # `workers=0` is the same cell on every host; the count CP-SAT picked is not.
    rows = _defaults_rows(tmp_path, (32, 16))
    with pytest.raises(ValueError, match="2 different thread counts"):
        check_uniform_configuration(rows)
    # A row that recorded no count is not a mismatch.
    check_uniform_configuration(_defaults_rows(tmp_path / "other", (32, None)))


def test_a_table_mixing_defaults_and_fj_ls_cp_sat_rows_is_refused(tmp_path: Path) -> None:
    rows = _defaults_rows(tmp_path)
    fj_ls = {
        "status": "feasible",
        "objective": 100.0,
        "workers": 1,
        "seed": 42,
        "parameters": "num_workers:1,...",
    }
    _write_result(tmp_path, "cpsat", "fjls", fj_ls, trace=[(1.0, 100.0)])
    with pytest.raises(ValueError, match="cpsat results span 2 configurations"):
        check_uniform_configuration([*rows, _score(tmp_path, "fjls", engine="cpsat")])


def _killed_cpsat_row(tmp_path: Path, instance: str) -> Scored:
    """A CP-SAT row as `run_benchmark.write_failure_result` writes it at defaults."""
    killed: dict[str, object] = {
        "status": "killed",
        "message": "exceeded 960.0s wall clock",
        "objective": None,
        "budget_seconds": 60.0,
        "driver_arm": {"workers": 0},
    }
    _write_result(tmp_path, "cpsat", instance, killed)
    return _score(tmp_path, instance, engine="cpsat")


def test_a_killed_row_does_not_read_as_a_second_build(tmp_path: Path) -> None:
    rows = [*_defaults_rows(tmp_path), _killed_cpsat_row(tmp_path, "inst1")]
    assert versions_line(rows) == "CBLS commit abc1234; OR-Tools 9.15.6755"


def test_a_table_whose_cp_sat_rows_were_all_killed_still_names_its_mode(
    tmp_path: Path,
) -> None:
    cbls_row = _defaults_rows(tmp_path)[0]
    rows = [cbls_row, _killed_cpsat_row(tmp_path, "inst0")]
    assert cpsat_at_defaults(rows)
    assert versions_line(rows) == "CBLS commit abc1234; OR-Tools not recorded"


def test_a_killed_row_whose_arm_disagrees_with_the_completed_rows_is_refused(
    tmp_path: Path,
) -> None:
    # The killed row's arm names the mode where no completed row does, so a
    # hand-merged directory must not let it relabel an fj+ls table.
    fj_ls: dict[str, object] = {"status": "feasible", "objective": 100.0, "workers": 1}
    _write_result(tmp_path, "cpsat", "fjls", fj_ls, trace=[(1.0, 100.0)])
    rows = [_killed_cpsat_row(tmp_path, "inst0"), _score(tmp_path, "fjls", engine="cpsat")]
    with pytest.raises(ValueError, match="cpsat results span 2 values of workers"):
        check_uniform_configuration(rows)


@pytest.mark.parametrize(
    ("workers", "said"),
    [(0, "CP-SAT at its defaults (workers per row)"), (1, "CP-SAT 1 worker(s)")],
    ids=["defaults", "fj-ls"],
)
def test_the_run_record_names_cp_sat_at_its_defaults(workers: int, said: str) -> None:
    record: dict[str, object] = {"concurrency": {"jobs": 1, "cpsat_workers": workers}}
    assert said in "\n".join(run_record_section(record, 1))
