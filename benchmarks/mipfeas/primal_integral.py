"""Score MIPfeas runs by Primal Integral and write the comparison table.

The penalty is the one MIPfeas's own scoring script computes (#506):
`create_primalintegral.py`, in the results archive of 2026-11-23 linked from
https://www.gams.com/blog/2026/03/expanding-the-focus-introducing-the-mipfeas-benchmark/.
For the incumbent at time t it is

    p(t) = round((x(t) - x*) / max(|x(t)|, |x*|, 1), 6)

with p = 2 while no feasible solution has been found and p = 1 when incumbent and
reference have opposite signs. An incumbent better than the reference (a negative
p) scores the whole run 2. The blog's text has no floor of 1 and no rounding. The
script also scores 2 a run that ends over 1 s early with p > 0, and one whose
times or incumbents are not monotone; this scorer does neither. The Primal Integral
is the time average over the budget,

    P(T) = (1/T) * integral of p(t) from 0 to T,

so P lies in [0, 2]: 0 is "optimal immediately", 2 is "never feasible". Rewarding
*early* good solutions is the point — it is the question a local-search heuristic
is built to answer, unlike gap-to-optimal at the time limit.

Every row reported feasible must also carry an independent verdict from
`verify_solution.py` — its solution checked against the original instance file
with a reader neither engine uses (issue #138). A row whose solution fails that
check, or that carries no verdict at all, publishes **no objective and no Primal
Integral**, and is left out of the aggregates rather than scored as a failure:
the run did find a point, it was simply rejected, and scoring it 2.0 would be
publishing a derived number of its own. `--allow-unverified` relaxes the
"carries no verdict" half for an older results directory; nothing relaxes a
failed check.

Usage:
    python primal_integral.py --results-dir results --budget 600 \
        --roster benchmarks/instances/mipfeas/roster.csv \
        --out results/comparison.csv --report results/parity.md

The table is scored BESIDE the results, not into `benchmarks/instances/mipfeas/`.
Following a printed command must not be able to replace a published table with a
half-finished run (issue #103), which is the same rule `run_benchmark.py` prints
at the end of a run.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

# Run as a script (`python benchmarks/mipfeas/primal_integral.py`, the documented
# form), only this file's own directory is on sys.path; the repository root is
# what makes `benchmarks.common` importable from any working directory.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common.primal_integral import (  # noqa: E402
    NO_SOLUTION_GAP,
    SIGN_FLIP_GAP,
    ZERO_TOLERANCE,
    primal_integral,
    shifted_geometric_mean,
)
from benchmarks.common.records import atomic_write, csv_text, read_json_object  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable

#: An incumbent below a *proven* optimum is not a good result, it is a bug — a
#: violated constraint, a wrong objective, a mis-transcribed row. Its run scores 2,
#: which alone would read as a run that found nothing, so it is flagged as well.
#: 232 of the 233 references are proven optima.
BELOW_REFERENCE_TOLERANCE = 1e-6

ENGINES = ("cbls", "cpsat")

#: The config key that names each engine's mode in the table's wording: CBLS's
#: thread count, CP-SAT's `workers` (0 at its defaults, #284).
MODE_KEYS = {"cbls": "threads", "cpsat": "workers"}

#: The only verification verdict that lets a feasible row publish its objective.
#: `fail` is a rejected solution and `error` a check that could not run; both
#: withhold, and both stay distinguishable in the published row.
VERIFICATION_PASS = "pass"

#: A solution the checker read and rejected, as opposed to one it could not check.
VERIFICATION_FAIL = "fail"

#: What a row that had nothing to verify reports: the run found no solution, so
#: there is no point to check and no objective to withhold. Kept distinct from
#: `unverified` so a defect counter cannot mistake one for the other.
NOT_APPLICABLE = "not_applicable"

#: What a feasible row with no verdict file at all reports.
UNVERIFIED = "unverified"

#: Size of the full MIPfeas roster. Anything smaller is a wiring check, and the
#: table says so in its header — a partial run read as the published result is
#: the recurring way this repo has published a wrong number.
FULL_ROSTER_SIZE = 233

#: How many solves the driver's resume spends on a row that lost portfolio workers
#: (#170) before it leaves the row refused. The same reasoning as the driver's
#: MAX_VERIFY_ATTEMPTS: a worker starved by a cap hit under load may run on a
#: second pass, but one whose footprint does not fit the cap loses it every time,
#: and re-paying a whole budget on every resume of a roster that cannot converge
#: buys nothing. Here rather than in the driver because the scorer's message
#: quotes it, and the driver already imports from this module.
MAX_WORKER_LOSS_ATTEMPTS = 2

#: Result keys describing *how* a run was configured. Two results disagreeing on any
#: of them are not comparable. The driver resumes on file existence alone and
#: defaults to one results directory whatever the flags, so a flag changed between
#: invocations would otherwise be averaged into a single table with nothing to show
#: for it — and these are exactly the flags measured to move the aggregate.
CONFIG_KEYS = (
    "seed",
    "threads",
    "share_objective_bound",
    "feasibility_tolerance",
    "compound_moves",
    "objective_tie_break",
    "inf_clamp",
    "propagate_bounds",
    "max_propagation_passes",
    "lns",
    "lns_interval",
    "novelty_prob",
    "unproductive_iters",
    "perturbation_period",
    "fpr_prob",
    "lns_repair_fpr",
    "workers",
    "parameters",
)

#: The engine knobs `cbls_mipfeas` takes as flags (#267, #423), at the values rows
#: written before those flags ran: LNS on at interval 3, the engine's defaults for
#: the other three of #267, and both FPR arms off. A key at this value is dropped
#: from the config cell, so a row without the key and a default row share one cell
#: and every table scored before the flags stays byte-identical.
TUNABLE_DEFAULTS: dict[str, object] = {
    "lns": True,
    "lns_interval": 3,
    "novelty_prob": 0.5,
    "unproductive_iters": 300,
    "perturbation_period": 100,
    "fpr_prob": 0.0,
    "lns_repair_fpr": False,
}

#: The other engine flags in CONFIG_KEYS at `cbls_mipfeas`'s defaults (#438). Unlike
#: TUNABLE_DEFAULTS these stay in the cell at their defaults, so a full-roster table
#: must carry each at exactly this value; `objective_tie_break` off is dropped from
#: the cell by `config_string`, so a missing key reads as off.
ENGINE_FLAG_DEFAULTS: dict[str, bool | float] = {
    "compound_moves": True,
    "objective_tie_break": True,
    "inf_clamp": 1.0e7,
    "propagate_bounds": True,
    "max_propagation_passes": 10,
}


def config_string(result: dict[str, object]) -> str:
    """The `config` cell: every CONFIG_KEYS entry the result carries.

    One key is back-filled, the opt-in engine flag (`objective_tie_break`, #218)
    dropped when off, and the tunable knobs of #267 and #423 (TUNABLE_DEFAULTS) dropped at their
    defaults. `share_objective_bound` (#179) names no behaviour at one thread -- a
    single `solve()` has no pool -- so a single-threaded row without it IS the
    default configuration and is read as such. A PORTFOLIO row without it is left
    so, and the uniformity check keeps refusing to average it with portfolio rows
    that carry it: which arm it matches is exactly what the key records.
    """
    cells = dict(result)
    if "share_objective_bound" not in cells and cells.get("threads") == 1:
        cells["share_objective_bound"] = True
    # The objective tie-break (#218) the other way round: its off arm is what
    # every row written before the flag ran, so off is DROPPED rather than
    # back-filled. Off rows then share one cell, which also keeps every table
    # scored before the flag byte-identical, and only an on-arm row carries the
    # key. The tie-break is on by default (#226), so a default row carries
    # `objective_tie_break=True` and does not match a table scored before #226:
    # that table was measured on the old default and must be regenerated, not
    # averaged in.
    if cells.get("objective_tie_break") is False:
        del cells["objective_tie_break"]
    # The tunable knobs (#267, #423), the same rule at their pre-flag values. The type is
    # compared too, because `1 == True` in Python: `lns=1` is not the default.
    for key, default in TUNABLE_DEFAULTS.items():
        if key in cells and type(cells[key]) is type(default) and cells[key] == default:
            del cells[key]
    return ";".join(f"{k}={cells[k]}" for k in CONFIG_KEYS if k in cells)


class Verification(NamedTuple):
    """One row's independent verdict, as `verify_solution.py` recorded it."""

    #: `pass`, `fail`, `error`, or `unverified` when no verdict file exists.
    verdict: str
    #: Stable machine-readable code: `row_violation`, `missing_solution_file`, ...
    reason: str
    #: A pass whose worst violation reached 10% of its tolerance. A flag to look
    #: at, never a reason to withhold.
    marginal: bool
    #: The tolerances the verdict was reached under, so a table cannot silently
    #: mix two of them.
    tolerances: str
    #: The human sentence behind `reason`. Published in the failure section of the
    #: report: a stable code groups, a sentence is what tells the reader what to do.
    message: str = ""
    #: Columns SCIP found in the instance file, and constraints it held. A third
    #: reading of the same program, from a reader neither engine uses, which is
    #: what makes the engines' own shape counts checkable rather than merely
    #: disclosed (issue #139).
    n_columns: int | None = None
    n_rows: int | None = None
    #: The loosest row tolerance any row of this instance earned, and the row that
    #: earned it. The row check is `1e-6 + 1e-9 * row_scale`, where `row_scale` is
    #: `max(|lower|, |upper|, sum|a_ij x_j|)` -- unbounded, so "the solution
    #: satisfies every row to tolerance" is only as strong as the largest
    #: tolerance that was granted. Published rather than argued about. None when
    #: the verdict does not record it.
    max_row_tolerance: float | None = None
    loosest_row: str = ""


#: The verdict of a row nobody checked. Not a NamedTuple default, because a row
#: that was never *reported feasible* has nothing to verify and gets this too.
NO_VERDICT = Verification(UNVERIFIED, "no_verdict_file", False, "")


def read_verification(results_dir: Path, engine: str, instance: str) -> Verification:
    """Read `<engine>/<instance>.verify.json`, or report that there is none."""
    path = results_dir / engine / f"{instance}.verify.json"
    if not path.exists():
        return NO_VERDICT
    try:
        record: dict[str, object] = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON (a job killed mid-write?)") from exc
    tolerances = record.get("tolerances")
    columns = record.get("n_columns")
    rows = record.get("n_rows")
    row_tolerance = record.get("max_row_tolerance")
    return Verification(
        verdict=str(record.get("verdict", UNVERIFIED)),
        reason=str(record.get("reason", "")),
        marginal=bool(record.get("marginal", False)),
        tolerances=(
            ";".join(f"{k}={v}" for k, v in sorted(tolerances.items()))
            if isinstance(tolerances, dict)
            else ""
        ),
        message=str(record.get("message", "")),
        # A verdict the driver wrote for a checker that died carries no shape at
        # all, and the verifier's own error verdicts carry zeroes where it never
        # got as far as reading the file. Neither is a reading of the program, so
        # neither may enter the cross-check.
        n_columns=int(columns) if isinstance(columns, int) and columns > 0 else None,
        n_rows=int(rows) if isinstance(rows, int) and rows > 0 else None,
        max_row_tolerance=(
            float(row_tolerance) if isinstance(row_tolerance, (int, float)) else None
        ),
        loosest_row=str(record.get("loosest_row", "")),
    )


def withholds(status: str, verification: Verification, require_verification: bool) -> bool:
    """Whether this row must publish no objective and no derived score.

    Only a feasible row can be withheld — the others have no objective to begin
    with. A `fail` always withholds; a missing verdict withholds unless the
    caller opted out, which is what an older results directory needs.
    """
    if status == "solution_write_error":
        # The search found a point and only the dump failed. Publishing it would
        # score the row 2.0 -- a derived number for a row nothing could check,
        # which is exactly what this rule exists to prevent -- and charge a disk
        # error to the search.
        return True
    if status != "feasible":
        return False
    if verification.verdict == VERIFICATION_PASS:
        return False
    return not (verification.verdict == UNVERIFIED and not require_verification)


def _script_gap(incumbent: float, reference: float) -> float:
    """The script's signed gap: negative for an incumbent better than the reference."""
    return round((incumbent - reference) / max(abs(incumbent), abs(reference), 1.0), 6)


def script_penalty(incumbent: float | None, reference: float) -> float:
    """`create_primalintegral.py`'s penalty for one incumbent (module docstring)."""
    if incumbent is None:
        return NO_SOLUTION_GAP
    gap = _script_gap(incumbent, reference)
    if gap < 0:
        return NO_SOLUTION_GAP
    if incumbent * reference < 0:
        return SIGN_FLIP_GAP
    return abs(gap)  # not `gap`: a tiny negative difference rounds to -0.0


def beats_reference(trace: list[tuple[float, float]], reference: float) -> bool:
    """Whether any incumbent is better than the reference, by the script's rounding."""
    return any(_script_gap(objective, reference) < 0 for _, objective in trace)


def script_integral(trace: list[tuple[float, float]], reference: float, budget: float) -> float:
    """`create_primalintegral.py`'s primal integral: 2 for the whole run if any
    incumbent is better than the reference, else `script_penalty`'s time average."""
    if beats_reference(trace, reference):
        return NO_SOLUTION_GAP
    return primal_integral(trace, reference, budget, gap=script_penalty)


class Scored(NamedTuple):
    instance: str
    engine: str
    status: str
    objective: float | None
    reference_value: float
    reference_kind: str
    final_gap: float
    #: True when a proven optimum was beaten — a bug signal, not an achievement.
    below_reference: bool
    primal_integral: float
    #: The solve call only -- a result file's `wall_seconds`, named for the solve
    #: here because the table carries `setup_seconds` beside it. It can exceed the
    #: budget: search initialisation is not bounded by the deadline, so a large
    #: model's first batch runs to completion whatever the clock says. That is a
    #: different effect from `setup_seconds` below and the two are separate
    #: columns so a reader can tell them apart (issue #139).
    solve_seconds: float | None
    #: Instance read + model build + bound propagation: everything outside the
    #: solve bracket. Blank when the result file does not record it.
    setup_seconds: float | None
    n_vars: int | None
    n_cons: int | None
    #: Peak resident set of the job, so a full-roster run's concurrency can be
    #: sized from measurement rather than guessed.
    peak_rss_kib: int | None
    #: Columns the adapter narrowed for a CBLS-side reason, *after* implied bounds
    #: were derived: the `inf_clamp` fallback on a column nothing bounds, OR the
    #: int32 clip on an integer column whose (finite) bounds exceed what
    #: `Model::int_var` can hold. Both are restrictions the baseline does not
    #: share, so "both engines solved the same program" is only checkable if this
    #: is published next to the score.
    n_clamped_bounds: int | None
    #: Columns the MPS left unbounded on at least one side — the exposure the
    #: clamp would have covered in full had propagation not run. NOT a superset
    #: of `n_clamped_bounds`, which also counts the int32 clip on a column the
    #: file bounded, so the difference of the two is not "what propagation
    #: removed".
    n_unbounded_columns: int | None
    #: Columns whose bounds propagation tightened, unbounded or not.
    n_bounds_tightened: int | None
    #: The run's configuration, so a table cannot silently mix two of them.
    config: str
    #: Whether the incumbent profile came from the engine's log or is a single end
    #: point. A systematic log-format change would otherwise score every CP-SAT
    #: instance near 2.0, indistinguishable from "CP-SAT is bad".
    trace_source: str
    #: How many incumbents the profile actually records, counted from the trace
    #: FILE so it is the same measurement for both engines rather than either
    #: runner's self-report. `trace_source` says the recorder ran; this says how
    #: much it recorded, and the two come apart: a callback that fired once and
    #: stopped is `callback` with one point.
    trace_points: int
    #: The engine's own verdict, where it has one finer than `status` (CP-SAT's
    #: OPTIMAL / FEASIBLE / NOT_SOLVED / MODEL_INVALID). An INFEASIBLE here on a
    #: roster of known-feasible instances is a red flag about CP-SAT's integer
    #: scaling, and would otherwise be indistinguishable from a plain timeout.
    solver_status: str
    provenance: str
    #: Linear constraints the baseline holds that bound nothing on either side --
    #: the MPS `N` rows after the objective. The one known-benign way the two
    #: engines' constraint counts differ, recorded so the cross-check can subtract
    #: it instead of arguing about it after the fact.
    n_free_cons: int | None
    #: Whatever the job recorded about why it did not search: the driver's kill
    #: message, the reader's exception, the adapter's rejection. Published so a
    #: dead job does not show up in the table as a mere gap.
    message: str
    #: The independent verdict on this row's solution: `pass`, `fail`, `error`,
    #: or `unverified`. Only `pass` lets the objective above be a number.
    verification: str
    #: Why, as a stable code a counter can group on.
    verification_reason: str
    #: A pass that came within 10% of a tolerance. Published, never withheld.
    verification_marginal: bool
    #: True when the objective and the score were withheld because of the verdict.
    withheld: bool
    #: The tolerances the verdict was reached under; not a column, but compared
    #: across rows so one table cannot mix two of them.
    verification_tolerances: str
    #: The verifier's sentence for this row, published in the report's failure
    #: section. Empty for a row it accepted.
    verification_message: str
    #: Columns and constraints SCIP read from the instance file while verifying
    #: this row: the third opinion the model-shape cross-check needs. None when
    #: the row carries no verdict.
    checker_n_vars: int | None
    checker_n_cons: int | None
    #: The loosest row tolerance this row's verdict granted, and the row that
    #: earned it. The row tolerance grows with the row's scale, so a pass says
    #: less on a model with large coefficients than on a small one. Blank when
    #: the verdict does not record it.
    verification_row_tolerance: float | None
    verification_loosest_row: str
    #: The threads the solve actually ran (#285): CBLS's `threads`, CP-SAT's
    #: `workers_started` read off its log (#284). At its defaults CP-SAT picks its
    #: own count, so this is the only record of it. None where not recorded.
    threads_used: int | None = None
    #: What the driver measured from outside the solver (`driver_measured`):
    #: the whole job's wall and CPU seconds, and their ratio, the CPU share the
    #: row actually got. None when the row does not record them.
    driver_wall_seconds: float | None = None
    driver_cpu_seconds: float | None = None
    cpu_wall_ratio: float | None = None
    #: The `config` cell of the arm a driver-written row (a killed job) says it
    #: ran under, from its nested `driver_arm`. Not a column and not compared:
    #: read only where the table names its mode, so a table whose CP-SAT rows
    #: were all killed still says which baseline it ran.
    arm_config: str = ""
    #: An incumbent or the final objective is better than the reference, so the run
    #: scores 2. Wider than `below_reference`: any reference, the script's rounding.
    beats_reference: bool = False


def load_trace(path: Path) -> list[tuple[float, float]]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        trace = [
            (float(row["time_seconds"]), float(row["objective"])) for row in csv.DictReader(fh)
        ]
    # One NaN or infinity turns every aggregate into NaN with no warning: the
    # geometric mean, the arithmetic mean and the median all propagate it.
    bad = [entry for entry in trace if not (math.isfinite(entry[0]) and math.isfinite(entry[1]))]
    if bad:
        raise ValueError(f"{path} has non-finite entries (e.g. {bad[0]})")
    return trace


def _provenance(result: dict[str, object]) -> str:
    """Whatever identifies the build that produced a result: commit SHA or version."""
    for key in ("commit_sha", "ortools_version"):
        value = result.get(key)
        if value is not None:
            return str(value)
    return "unknown"


def lost_workers(result: dict[str, object]) -> str | None:
    """Why a row cannot stand for the thread count it records (#170), or None.

    `threads` is a configuration key, so a row that says 8 threads when 3 workers
    ran would be averaged in as a valid 8-thread measurement. `ParallelSearch`
    absorbs a worker that dies inside the solve -- a `bad_alloc` under the
    driver's address-space cap is the realistic case -- and returns the
    survivors' result, so the runner publishes `workers_completed`.

    A row that reached the solve (it carries `wall_seconds`) with `threads > 1`
    and no count predates the column, and cannot establish that it lost nothing.
    A single-threaded row without one is accepted, because `cbls::solve` has one
    worker and a throw from it is a `solve_error` row. Rows that never reached the
    solve carry no count and no score, and CP-SAT rows carry no `threads` at all.

    The ONE rule: the scorer refuses what this names, and the driver's resume
    re-runs it (`needs_solve`), so the two cannot disagree about a row.
    """
    threads = result.get("threads")
    if not isinstance(threads, int) or isinstance(threads, bool):
        return None
    completed = result.get("workers_completed")
    if isinstance(completed, int) and not isinstance(completed, bool):
        if completed < threads:
            return (
                f"asked for {threads} threads but only {completed} portfolio workers "
                f"completed (see its worker_failures)"
            )
        return None
    if threads > 1 and "wall_seconds" in result:
        return (
            f"is a {threads}-thread row with no workers_completed count: it predates "
            f"the count, so whether every worker ran cannot be established"
        )
    return None


def refuse_lost_workers(result: dict[str, object], result_path: Path) -> None:
    """Refuse a row `lost_workers` names, as `score_instance` refuses another budget."""
    problem = lost_workers(result)
    if problem is not None:
        raise ValueError(
            f"{result_path} {problem}. It is not a measurement at the thread count it "
            f"records. Resuming the run re-runs it (up to "
            f"{MAX_WORKER_LOSS_ATTEMPTS} attempts); if the loss recurs, give each job "
            f"more memory (--mem-limit-gb) or fewer threads (--cbls-threads)."
        )


def score_instance(
    instance: str,
    engine: str,
    reference_value: float,
    reference_kind: str,
    results_dir: Path,
    budget: float,
    require_verification: bool = True,
) -> Scored:
    result_path = results_dir / engine / f"{instance}.json"
    if not result_path.exists():
        # Not run is not the same as ran-and-failed: scoring it 2 would report a
        # gap in the harness as a gap in the solver. Excluded from the aggregates.
        return Scored(
            instance=instance,
            engine=engine,
            status="not_run",
            objective=None,
            reference_value=reference_value,
            reference_kind=reference_kind,
            final_gap=math.nan,
            below_reference=False,
            primal_integral=math.nan,
            solve_seconds=None,
            setup_seconds=None,
            n_vars=None,
            n_cons=None,
            peak_rss_kib=None,
            n_clamped_bounds=None,
            n_unbounded_columns=None,
            n_bounds_tightened=None,
            n_free_cons=None,
            message="no result file was written for this job",
            config="",
            trace_source="",
            trace_points=0,
            solver_status="",
            provenance="n/a",
            verification=UNVERIFIED,
            verification_reason="not_run",
            verification_marginal=False,
            withheld=False,
            verification_tolerances="",
            verification_message="",
            checker_n_vars=None,
            checker_n_cons=None,
            verification_row_tolerance=None,
            verification_loosest_row="",
        )

    try:
        result: dict[str, object] = json.loads(result_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{result_path} is not valid JSON (a job killed mid-write?)") from exc

    # A result produced under a different budget cannot be scored against this one:
    # holding its last incumbent over a longer budget silently improves its Primal
    # Integral. Reachable by ordinary use — the driver resumes on file existence and
    # defaults to one results directory whatever the budget, so a smoke-then-full
    # sequence would otherwise fold 60s results into a 600s table.
    recorded = result.get("budget_seconds")
    if isinstance(recorded, (int, float)) and abs(float(recorded) - budget) > 1e-9:
        raise ValueError(
            f"{result_path} was produced at a {recorded}s budget but is being scored "
            f"at {budget}s. Re-run those jobs, or score at the budget they used."
        )
    refuse_lost_workers(result, result_path)
    status = str(result.get("status", "unknown"))
    raw_objective = result.get("objective")
    objective = float(raw_objective) if isinstance(raw_objective, (int, float)) else None
    # Kept across the withholding below. `below_reference` is a defect flag, not a
    # published number, and nearly every reference is a proven optimum
    # (BELOW_REFERENCE_TOLERANCE) -- dropping it for a row the checker rejected
    # would disable the cheapest gate this benchmark has on precisely the rows
    # most likely to trip it.
    reported_objective = objective

    verification = read_verification(results_dir, engine, instance)
    if status not in ("feasible", "solution_write_error"):
        # Nothing was reported, so nothing is unchecked. Said explicitly, because a
        # counter grouping on this column would otherwise read every no-solution
        # row as one nobody verified.
        verification = verification._replace(verdict=NOT_APPLICABLE, reason="", marginal=False)
    withheld = withholds(status, verification, require_verification)
    if withheld:
        # The whole of the rule: no objective, and therefore no gap, no Primal
        # Integral and no place in the aggregates. An empty trace below makes the
        # profile unscorable rather than scoring it as never-feasible, which
        # would be a derived number of its own.
        objective = None

    trace = load_trace(results_dir / engine / f"{instance}.trace.csv")
    trace_points = len(trace)
    if status == "feasible" and objective is not None:
        # The end state, as the script's `E` record holds it: no time at the buzzer,
        # but checked against the reference like any incumbent. It is also the whole
        # profile of a result that has none.
        trace = [*trace, (budget, objective)]
    if status != "feasible" or withheld:
        trace = []

    wall = result.get("wall_seconds")
    # `setup_seconds` where the runner wrote it; otherwise its two halves, so a
    # result that recorded only the read (a build that threw) still reports what
    # it measured. None when the result records neither (#139).
    setup = result.get("setup_seconds")
    if not isinstance(setup, (int, float)):
        halves = [result.get(k) for k in ("read_seconds", "build_seconds")]
        measured = [float(h) for h in halves if isinstance(h, (int, float))]
        setup = sum(measured) if measured else None
    n_vars = result.get("n_vars")
    n_cons = result.get("n_cons")
    peak_rss = result.get("peak_rss_kib")
    clamped = result.get("n_clamped_bounds")
    unbounded = result.get("n_unbounded_columns")
    tightened = result.get("n_bounds_tightened")
    free_cons = result.get("n_free_cons")
    threads = result.get("threads" if engine == "cbls" else "workers_started")
    raw_driver = result.get("driver_measured")
    driver: dict[str, object] = raw_driver if isinstance(raw_driver, dict) else {}
    raw_arm = result.get("driver_arm")
    return Scored(
        instance=instance,
        engine=engine,
        status=status,
        objective=objective,
        reference_value=reference_value,
        reference_kind=reference_kind,
        final_gap=math.nan if withheld else script_penalty(objective, reference_value),
        below_reference=(
            reference_kind == "opt"
            and reported_objective is not None
            and reported_objective
            < reference_value - BELOW_REFERENCE_TOLERANCE * (abs(reference_value) + 1)
        ),
        primal_integral=(math.nan if withheld else script_integral(trace, reference_value, budget)),
        solve_seconds=float(wall) if isinstance(wall, (int, float)) else None,
        setup_seconds=float(setup) if isinstance(setup, (int, float)) else None,
        n_vars=int(n_vars) if isinstance(n_vars, int) else None,
        n_cons=int(n_cons) if isinstance(n_cons, int) else None,
        peak_rss_kib=int(peak_rss) if isinstance(peak_rss, int) else None,
        n_clamped_bounds=int(clamped) if isinstance(clamped, int) else None,
        n_unbounded_columns=int(unbounded) if isinstance(unbounded, int) else None,
        n_bounds_tightened=int(tightened) if isinstance(tightened, int) else None,
        n_free_cons=int(free_cons) if isinstance(free_cons, int) else None,
        message=str(result.get("message", "")),
        config=config_string(result),
        trace_source=str(result.get("trace_source", "")),
        trace_points=trace_points,
        solver_status=str(result.get("cpsat_status", "")),
        provenance=_provenance(result),
        verification=verification.verdict,
        verification_reason=verification.reason,
        verification_marginal=verification.marginal,
        withheld=withheld,
        verification_tolerances=verification.tolerances,
        verification_message=verification.message,
        checker_n_vars=verification.n_columns,
        checker_n_cons=verification.n_rows,
        verification_row_tolerance=verification.max_row_tolerance,
        verification_loosest_row=verification.loosest_row,
        threads_used=threads
        if isinstance(threads, int) and not isinstance(threads, bool)
        else None,
        driver_wall_seconds=_measured(driver, "wall_seconds"),
        driver_cpu_seconds=_measured(driver, "cpu_seconds"),
        cpu_wall_ratio=_measured(driver, "cpu_wall_ratio"),
        arm_config=config_string(raw_arm) if isinstance(raw_arm, dict) else "",
        beats_reference=beats_reference(trace, reference_value),
    )


def _measured(measured: dict[str, object], key: str) -> float | None:
    """One `driver_measured` number, or None where the driver recorded none."""
    value = measured.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


class Summary(NamedTuple):
    engine: str
    scored: int
    not_run: int
    feasible: int
    matched_reference: int
    #: Runs that beat a proven optimum. Any non-zero value is a defect to chase,
    #: not a result to publish.
    below_reference: int
    invalid_model: int
    #: Jobs that neither found a solution nor honestly searched for one — killed by
    #: the driver's timeout or memory cap, or failed to read the instance. Scored
    #: as no-solution, but surfaced separately: a harness failure and a search
    #: failure look identical in the aggregate otherwise.
    errored: int
    #: Rows whose solution the independent checker rejected. Any non-zero value
    #: is a defect to chase before anything else in this table means anything.
    verification_failed: int
    #: Feasible rows with no usable verdict — never checked, or the checker
    #: itself could not run. Withheld like a failure, counted apart from one.
    unverified: int
    #: Passing rows whose worst violation came within 10% of its tolerance.
    verification_marginal: int
    shifted_geomean: float
    arithmetic_mean: float
    median: float
    q1: float
    q3: float


def summarize(rows: list[Scored], engine: str) -> Summary:
    mine = [r for r in rows if r.engine == engine]
    ran = [r for r in mine if r.status != "not_run"]
    # A withheld row ran, but published nothing: it is excluded from the
    # aggregates exactly as a not-run row is, and counted where a reader will see
    # it instead of averaged into a number that would look like a search result.
    published = [r for r in ran if not r.withheld]
    integrals = [r.primal_integral for r in published]
    # "inclusive": the default extrapolates on small samples and can report an IQR
    # bound outside the metric's own [0, 2] range — a negative Primal Integral in a
    # file whose whole job is to be quoted.
    quartiles = (
        statistics.quantiles(integrals, n=4, method="inclusive")
        if len(integrals) > 1
        else [math.nan] * 3
    )
    return Summary(
        engine=engine,
        scored=len(published),
        not_run=len(mine) - len(ran),
        feasible=sum(1 for r in published if r.status == "feasible"),
        matched_reference=sum(1 for r in published if r.final_gap < ZERO_TOLERANCE),
        # Over every row that ran, withheld or not: beating a proven optimum is a
        # defect signal rather than a published number, and a rejected solution is
        # the likeliest place for one.
        below_reference=sum(1 for r in ran if r.below_reference),
        invalid_model=sum(1 for r in published if r.status == "invalid_model"),
        errored=sum(
            1 for r in published if r.status not in ("feasible", "no_solution", "invalid_model")
        ),
        verification_failed=sum(1 for r in ran if r.verification == VERIFICATION_FAIL),
        # Keyed on the verdict, not on `withheld`: --allow-unverified withholds
        # nothing, and that is the run where a count of unchecked rows matters most.
        unverified=sum(
            1
            for r in ran
            if r.verification not in (VERIFICATION_PASS, VERIFICATION_FAIL, NOT_APPLICABLE)
        ),
        verification_marginal=sum(1 for r in published if r.verification_marginal),
        shifted_geomean=shifted_geometric_mean(integrals),
        arithmetic_mean=statistics.fmean(integrals) if integrals else math.nan,
        median=statistics.median(integrals) if integrals else math.nan,
        q1=quartiles[0],
        q3=quartiles[2],
    )


def check_uniform_configuration(rows: list[Scored]) -> None:
    """Refuse to score results produced under more than one configuration.

    The budget guard in `score_instance` catches only the budget. Everything else —
    the seed, the tolerance, Novelty Jump, the bound clamp, CP-SAT's worker count —
    is a CLI flag, so two invocations into the same results directory would average
    two configurations into one table and look entirely normal doing it.
    """
    for engine in ENGINES:
        configs = {r.config for r in rows if r.engine == engine and r.config}
        if len(configs) > 1:
            raise ValueError(
                f"{engine} results span {len(configs)} configurations: {sorted(configs)}. "
                f"The driver resumes on file existence alone, so a flag changed between "
                f"invocations lands in the same results directory. Re-run the odd ones "
                f"out with --force, or score them into separate tables."
            )
        # A killed row's arm names the table's mode where no completed row does
        # (`_config_value`), so it must agree with the completed rows' cells. The
        # driver refuses a resume across modes; a hand-merged directory does not.
        key = MODE_KEYS[engine]
        modes = {_row_config_value(r, key) for r in rows if r.engine == engine} - {None}
        if len(modes) > 1:
            raise ValueError(
                f"{engine} results span {len(modes)} values of {key}: "
                f"{sorted(m for m in modes if m is not None)}, counting the arms of "
                f"killed rows. Re-run the odd ones out with --force, or score them "
                f"into separate tables."
            )
        # CP-SAT at its defaults records `workers=0` whatever count it picked, so
        # a directory resumed on a host with other cores, or under another cgroup
        # limit, mixes worker counts under one config cell (#285). The count it
        # started is the one place that shows. A row that recorded none is not a
        # mismatch.
        started = {r.threads_used for r in rows if r.engine == engine} - {None}
        if len(started) > 1:
            raise ValueError(
                f"{engine} results ran at {len(started)} different thread counts: "
                f"{sorted(n for n in started if n is not None)}. Re-run the odd ones out "
                f"with --force on one host, or score them into separate tables."
            )
    # The same hazard one layer down: verdicts reached under two different
    # tolerance sets are two different claims, and the table states only one.
    tolerances = {r.verification_tolerances for r in rows if r.verification_tolerances}
    if len(tolerances) > 1:
        raise ValueError(
            f"the verdicts span {len(tolerances)} tolerance sets: {sorted(tolerances)}. "
            f"Re-verify them under one, or score them into separate tables."
        )


# ---------------------------------------------------------------------------
# Parity, defects and cross-checks.
#
# This benchmark is admitted because CP-SAT carries the reference implementation
# of the same jump-based algorithm -- correctness first, then performance against
# CP-SAT at its defaults, or its fj + ls workers in that mode
# (dev/benchmarks.md).
# The Primal Integral aggregate answers the second half. Everything below is the
# first half: who reached feasibility where, what the two engines disagree about,
# and which rows are defects rather than results (issue #139).


#: A row that reached feasibility and published it.
PARITY_FEASIBLE = "feasible"

#: A row that searched honestly and found nothing.
PARITY_NO_SOLUTION = "no_solution"

#: A row that cannot answer the parity question either way: it never ran, it was
#: killed, its model was rejected, or its solution was withheld. Counting one of
#: these as "did not reach feasibility" would charge a harness failure to the
#: search, the mistake `not_run` is kept out of the aggregates to avoid.
PARITY_EXCLUDED = "excluded"

#: Statuses that mean the engine searched. Anything else is a job that did not
#: get as far as answering the question.
SEARCHED_STATUSES = (PARITY_FEASIBLE, PARITY_NO_SOLUTION)

#: Trace sources that mean the engine reported a genuine anytime profile: CP-SAT's
#: solver log, and the CBLS runner's progress callback. Anything else means the
#: scorer stood in a single end point, which is a harness condition and not a
#: search result -- a log-format change would otherwise average in silently.
HEALTHY_TRACE_SOURCES = ("log", "callback")

#: How far past the budget a solve may run before the report names it. Search
#: initialisation is not bounded by the deadline, so an overrun is expected on a
#: large model; a second of slack keeps ordinary scheduling jitter out of the list
#: while still catching the effect the column exists to show.
BUDGET_OVERRUN_TOLERANCE = 1.0


def parity_verdict(row: Scored) -> str:
    """Where `row` stands on the feasibility question: one of the PARITY_* codes."""
    # `not_run` is covered by the status test: it is not a status that searched.
    if row.withheld or row.status not in SEARCHED_STATUSES:
        return PARITY_EXCLUDED
    return PARITY_FEASIBLE if row.status == PARITY_FEASIBLE else PARITY_NO_SOLUTION


class Parity(NamedTuple):
    """Feasibility parity between the two engines, instance by instance."""

    #: Instances where both engines answered the question. The denominator of
    #: every set below, and stated wherever they are.
    considered: list[str]
    both_feasible: list[str]
    neither_feasible: list[str]
    #: engine -> the instances only that engine reached feasibility on. The two
    #: asymmetric difference sets, which are the central finding of a parity check.
    only: dict[str, list[str]]
    #: (instance, engine, why) for every row that could not take part.
    excluded: list[tuple[str, str, str]]
    #: engine -> feasible rows over the whole roster, excluded rows included in
    #: the denominator. Not the same denominator as the sets above, and said so.
    feasible: dict[str, int]
    roster_size: int

    @property
    def agreement(self) -> int:
        """Instances the two engines agree about, feasible or not."""
        return len(self.both_feasible) + len(self.neither_feasible)


def _exclusion_reason(row: Scored) -> str:
    if row.status == "not_run":
        return "not run"
    if row.status not in SEARCHED_STATUSES:
        # Checked before `withheld`, which is also true of a row whose solution
        # could not be written: "the disk failed" is the reason there, not
        # "nobody checked a solution that was never written".
        return f"did not search (status {row.status})"
    if row.withheld:
        return f"withheld ({row.verification}: {row.verification_reason or 'no reason recorded'})"
    return f"status {row.status}"


def compare_feasibility(rows: list[Scored], engines: tuple[str, ...] = ENGINES) -> Parity:
    """Who reached feasibility where, and where the two engines differ."""
    by_instance: dict[str, dict[str, Scored]] = {}
    for row in rows:
        by_instance.setdefault(row.instance, {})[row.engine] = row

    considered: list[str] = []
    both: list[str] = []
    neither: list[str] = []
    only: dict[str, list[str]] = {engine: [] for engine in engines}
    excluded: list[tuple[str, str, str]] = []
    feasible = {engine: 0 for engine in engines}

    for instance, per_engine in by_instance.items():
        verdicts: dict[str, str] = {}
        for engine in engines:
            scored_row = per_engine.get(engine)
            verdict = PARITY_EXCLUDED if scored_row is None else parity_verdict(scored_row)
            verdicts[engine] = verdict
            if verdict == PARITY_FEASIBLE:
                feasible[engine] += 1
            elif verdict == PARITY_EXCLUDED:
                excluded.append(
                    (
                        instance,
                        engine,
                        "no row in this table"
                        if scored_row is None
                        else _exclusion_reason(scored_row),
                    )
                )
        if any(v == PARITY_EXCLUDED for v in verdicts.values()):
            continue
        considered.append(instance)
        reached = [e for e in engines if verdicts[e] == PARITY_FEASIBLE]
        if len(reached) == len(engines):
            both.append(instance)
        elif not reached:
            neither.append(instance)
        else:
            for engine in reached:
                only[engine].append(instance)

    return Parity(
        considered=sorted(considered),
        both_feasible=sorted(both),
        neither_feasible=sorted(neither),
        only={engine: sorted(names) for engine, names in only.items()},
        excluded=sorted(excluded),
        feasible=feasible,
        roster_size=len(by_instance),
    )


class ShapeDisagreement(NamedTuple):
    """One instance the two readers -- or the checker -- disagree about."""

    instance: str
    #: `variables` or `constraints`.
    kind: str
    #: The counts, rendered, so the line stands on its own in a report.
    counts: str
    #: Whether the stated rule accounts for the difference.
    benign: bool
    explanation: str


#: The rule, stated once and quoted into the report so the table and the prose
#: cannot drift apart.
SHAPE_RULE = (
    "Variable counts must agree exactly: every reader enumerates the same MPS "
    "COLUMNS section, so a difference there is a reader defect, never benign. "
    "Constraint counts may differ by exactly the free rows the baseline keeps -- "
    "the MPS `N` rows after the first, which is the objective. OR-Tools' "
    "ModelBuilder holds each remaining `N` row as a linear constraint with "
    "infinite bounds; the CBLS adapter drops them, and so does SCIP. A free row "
    "constrains nothing, so the two programs have the same feasible set and the "
    "difference is benign. Any other difference, in either direction, is flagged. "
    "The excuse also needs a THIRD reading to stand: the free-row count is "
    "self-reported by the baseline, so it is certified by the reader under test. "
    "A difference is benign only when the independent checker recorded a count "
    "and that count agrees with the CBLS adapter. Where no verdict exists -- "
    "neither engine reported a solution on that instance, or the checker was "
    "killed -- the excuse is unchecked and the row is flagged, because an "
    "instance both engines failed is exactly where a translation defect is the "
    "likeliest explanation for the double failure."
)


def _variable_disagreement(
    instance: str, counted: dict[str, int | None]
) -> ShapeDisagreement | None:
    """A variable-count difference, which the rule never excuses."""
    known = [v for v in counted.values() if v is not None]
    if len(set(known)) <= 1:
        return None
    return ShapeDisagreement(
        instance=instance,
        kind="variables",
        counts=" ".join(f"{k}={v}" for k, v in counted.items() if v is not None),
        benign=False,
        explanation="variable counts must agree exactly",
    )


def _constraint_disagreement(
    instance: str,
    engines: tuple[str, str],
    counted: dict[str, int | None],
    free: int | None,
) -> ShapeDisagreement | None:
    """A constraint-count difference, benign only where the free rows explain it."""
    first, second = engines
    mine, theirs, checker = counted[first], counted[second], counted["checker"]
    if mine is None or theirs is None:
        return None
    counts = " ".join(f"{k}={v}" for k, v in counted.items() if v is not None)
    if free is not None:
        counts += f" free_rows={free}"
    if mine != theirs:
        explained = free is not None and free > 0 and theirs - mine == free
        # The free rows excuse the baseline, never the third reader: SCIP drops
        # them too, so a genuinely benign difference still leaves the checker
        # agreeing with the adapter. Without this leg a checker that read a
        # different program entirely is published as `benign` the moment the two
        # engines happen to differ by exactly the free-row count -- which is the
        # disagreement this cross-check exists to catch.
        #
        # An ABSENT checker is not agreement, so absence flags (SHAPE_RULE says
        # why): `free_rows` is written only by cpsat_solve.py, so without SCIP the
        # excuse is certified by the reader under test alone.
        checker_agrees = checker is not None and checker == mine
        if explained and checker_agrees:
            explanation = f"{second} keeps {free} free row(s) the CBLS adapter drops"
        elif explained and checker is None:
            explanation = (
                f"the free rows would explain {second}, but no verdict recorded a third "
                "reading, so the excuse is unchecked"
            )
        elif explained:
            explanation = f"the free rows explain {second}, but the checker read a third count"
        else:
            explanation = "not accounted for by the free rows the baseline keeps"
        return ShapeDisagreement(
            instance=instance,
            kind="constraints",
            counts=counts,
            benign=explained and checker_agrees,
            explanation=explanation,
        )
    if checker is not None and checker != mine:
        # The engines agree and the third reader does not, which the free-row rule
        # cannot explain in either direction: SCIP drops free rows too.
        return ShapeDisagreement(
            instance=instance,
            kind="constraints",
            counts=counts,
            benign=False,
            explanation="the checker read a different constraint count from both engines",
        )
    return None


def cross_checked_instances(rows: list[Scored], engines: tuple[str, ...] = ENGINES) -> set[str]:
    """The instances where a shape comparison actually happened.

    Both engines must have a row AND both must have published counts. A killed
    job, a job that never ran, and a runner that died before writing its shape
    all leave `n_vars`/`n_cons` at None, and an instance like that was not
    checked -- it must not be reported as agreeing, which is this benchmark's
    entire admission ground asserted from no evidence.
    """
    if len(engines) != 2:
        raise ValueError(f"the cross-check compares exactly two engines, got {engines}")
    by_instance: dict[str, dict[str, Scored]] = {}
    for row in rows:
        by_instance.setdefault(row.instance, {})[row.engine] = row
    checked = set()
    for instance, per_engine in by_instance.items():
        sides = [per_engine.get(engines[0]), per_engine.get(engines[1])]
        if all(s is not None and s.n_vars is not None and s.n_cons is not None for s in sides):
            checked.add(instance)
    return checked


def cross_check_shapes(
    rows: list[Scored], engines: tuple[str, ...] = ENGINES
) -> list[ShapeDisagreement]:
    """Compare what each engine -- and the checker -- read from the same file.

    "Both engines solved the same program" is this benchmark's entire admission
    ground. Comparing the shapes, rather than letting each side merely *disclose*
    its own, is what tells a real disagreement from a benign one.
    """
    if len(engines) != 2:
        raise ValueError(f"the cross-check compares exactly two engines, got {engines}")
    pair = (engines[0], engines[1])
    by_instance: dict[str, dict[str, Scored]] = {}
    for row in rows:
        by_instance.setdefault(row.instance, {})[row.engine] = row

    found: list[ShapeDisagreement] = []
    for instance in sorted(by_instance):
        per_engine = by_instance[instance]
        a, b = per_engine.get(pair[0]), per_engine.get(pair[1])
        if a is None or b is None:
            continue
        checker_vars, *split_vars = _checker_reading(
            instance, "variables", a.checker_n_vars, b.checker_n_vars
        )
        checker_cons, *split_cons = _checker_reading(
            instance, "constraints", a.checker_n_cons, b.checker_n_cons
        )
        for kind, split in (("variables", split_vars), ("constraints", split_cons)):
            if split:
                found.append(
                    ShapeDisagreement(
                        instance=instance,
                        kind=kind,
                        counts=" ".join(f"checker={v}" for v in split),
                        benign=False,
                        explanation="the checker read two different shapes for the same file",
                    )
                )
        variables = {pair[0]: a.n_vars, pair[1]: b.n_vars, "checker": checker_vars}
        constraints = {pair[0]: a.n_cons, pair[1]: b.n_cons, "checker": checker_cons}
        free = b.n_free_cons if b.n_free_cons is not None else a.n_free_cons
        found += [
            d
            for d in (
                _variable_disagreement(instance, variables),
                _constraint_disagreement(instance, pair, constraints, free),
            )
            if d is not None
        ]
    return found


def _checker_reading(instance: str, kind: str, *values: int | None) -> tuple[int | None, ...]:
    """The checker's count for one instance, and any disagreement about it.

    The two verdicts are two SCIP readings of the *same* file, so them differing
    from each other is itself a finding -- and one that would otherwise vanish,
    because a single reading is all the rest of the cross-check consumes. Returns
    `(value, )` when they agree or only one exists, and `(None, a, b)` when they
    do not, so the caller can flag it and fall back to having no third opinion.
    """
    known = [v for v in values if v is not None]
    if len(set(known)) > 1:
        return (None, *known)
    return (known[0] if known else None,)


class TraceHealth(NamedTuple):
    """How many of an engine's profiles are real, over a stated denominator."""

    engine: str
    #: Rows the engine reported feasible. A run that found nothing has no
    #: incumbent profile to have, so it is not in the denominator.
    reported_feasible: int
    healthy: int
    #: Rows whose profile degraded to a single end point.
    degraded: int
    #: Rows from a results directory that recorded no `trace_source` at all.
    unrecorded: int
    #: Rows counted `healthy` whose profile nonetheless records at most one
    #: incumbent. Reported rather than reclassified: one improvement is a real
    #: profile, and a recorder that fired once and stopped is not distinguishable
    #: from it here -- but a run where this is most of the denominator is one to
    #: look at before quoting its anytime aggregate.
    single_point: int
    degraded_instances: list[str]
    unrecorded_instances: list[str]


def trace_health(rows: list[Scored], engine: str) -> TraceHealth:
    """Trace-health counts for one engine, with the denominator carried along."""
    mine = [r for r in rows if r.engine == engine and r.status == PARITY_FEASIBLE]
    degraded = sorted(
        r.instance for r in mine if r.trace_source and r.trace_source not in HEALTHY_TRACE_SOURCES
    )
    unrecorded = sorted(r.instance for r in mine if not r.trace_source)
    thin = [r for r in mine if r.trace_source in HEALTHY_TRACE_SOURCES and r.trace_points <= 1]
    return TraceHealth(
        engine=engine,
        reported_feasible=len(mine),
        healthy=len(mine) - len(degraded) - len(unrecorded),
        degraded=len(degraded),
        single_point=len(thin),
        unrecorded=len(unrecorded),
        degraded_instances=degraded,
        unrecorded_instances=unrecorded,
    )


class JobFailure(NamedTuple):
    """A job that did not produce an honest search result, and what it said."""

    instance: str
    engine: str
    #: `not_run`, `killed`, `read_error`, `verification`, ...
    kind: str
    reason: str


def job_failures(rows: list[Scored]) -> list[JobFailure]:
    """Every reason a row is missing or withheld, from the records that hold them.

    The driver writes a message on the job it kills, and the verifier on the
    solution it refuses. Publishing them keeps a dead job from appearing in the
    table as a blank whose reason lives only in a results directory nobody
    publishes.
    """
    failures: list[JobFailure] = []
    for row in sorted(rows, key=lambda r: (r.instance, r.engine)):
        if row.status not in SEARCHED_STATUSES:
            failures.append(
                JobFailure(
                    instance=row.instance,
                    engine=row.engine,
                    kind=row.status,
                    # `solver_status` before giving up. The baseline sets a
                    # message on these paths (#137), but an older results
                    # directory may not, and that is the CP-SAT defect
                    # class most likely to reach a published table -- "no message
                    # recorded" preserves nothing for the failure worth preserving.
                    reason=row.message or row.solver_status or "no message recorded",
                )
            )
        elif row.verification in (VERIFICATION_FAIL, "error") or (
            row.withheld and row.verification == UNVERIFIED
        ):
            failures.append(
                JobFailure(
                    instance=row.instance,
                    engine=row.engine,
                    kind=f"verification {row.verification}",
                    reason=" ".join(
                        part
                        for part in (
                            row.verification_reason,
                            f"-- {row.verification_message}" if row.verification_message else "",
                        )
                        if part
                    )
                    or "no reason recorded",
                )
            )
    return failures


class TimingSummary(NamedTuple):
    """Setup and solve time for one engine, kept apart on purpose.

    Two different effects hide behind a single wall-clock column. `setup` is work
    outside the solve bracket -- reading the instance, building the model,
    propagating bounds. `overrun` is solve time past the budget, which
    happens because search initialisation is not bounded by the deadline. A reader
    has to be able to tell them apart, so they are never summed here.
    """

    engine: str
    #: Rows whose result recorded a setup time. Zero when no result records one,
    #: in which case no magnitude for setup may be stated at all, and the report
    #: says so instead of guessing.
    setup_measured: int
    searched: int
    setup_median: float
    setup_max: float
    setup_max_instance: str
    #: The largest setup time as a fraction of the budget. The quantity the
    #: benchmark actually cares about: setup is not charged against the search,
    #: but it is charged against the wall clock a run is scheduled for.
    setup_max_budget_share: float
    overruns: int
    overrun_max: float
    overrun_max_instance: str


def timing_summary(rows: list[Scored], engine: str, budget: float) -> TimingSummary:
    mine = [r for r in rows if r.engine == engine and r.status in SEARCHED_STATUSES]
    setups = [(r.setup_seconds, r.instance) for r in mine if r.setup_seconds is not None]
    overruns = [
        (r.solve_seconds - budget, r.instance)
        for r in mine
        if r.solve_seconds is not None and r.solve_seconds - budget > BUDGET_OVERRUN_TOLERANCE
    ]
    worst_setup = max(setups, default=(math.nan, ""))
    worst_overrun = max(overruns, default=(math.nan, ""))
    return TimingSummary(
        engine=engine,
        setup_measured=len(setups),
        searched=len(mine),
        setup_median=statistics.median(v for v, _ in setups) if setups else math.nan,
        setup_max=worst_setup[0],
        setup_max_instance=worst_setup[1],
        setup_max_budget_share=worst_setup[0] / budget if setups and budget > 0 else math.nan,
        overruns=len(overruns),
        overrun_max=worst_overrun[0],
        overrun_max_instance=worst_overrun[1],
    )


class Defects(NamedTuple):
    """Everything in a run that is a bug rather than a result.

    Reported as a block ahead of the score, because every one of these makes the
    score below it mean less, and a column is not where a reader looking at a
    233-row table will notice one.
    """

    #: engine -> count, for the per-engine counters `summarize` already produces.
    verification_failed: dict[str, int]
    unverified: dict[str, int]
    below_reference: dict[str, int]
    invalid_model: dict[str, int]
    errored: dict[str, int]
    not_run: dict[str, int]
    verification_marginal: dict[str, int]
    #: Shape disagreements the stated rule does not account for. Not per engine:
    #: a disagreement is a property of the pair.
    shape_flagged: int
    #: Rows whose anytime profile degraded to a single point, summed over engines.
    trace_degraded: int

    @property
    def total(self) -> int:
        """How many defect findings this run carries, over every counter above."""
        per_engine = (
            self.verification_failed,
            self.unverified,
            self.below_reference,
            self.invalid_model,
            self.errored,
            self.not_run,
        )
        return (
            sum(sum(counter.values()) for counter in per_engine)
            + self.shape_flagged
            + self.trace_degraded
        )


def collect_defects(
    rows: list[Scored], summaries: list[Summary], engines: tuple[str, ...] = ENGINES
) -> Defects:
    by_engine = {s.engine: s for s in summaries}
    shapes = cross_check_shapes(rows, engines)
    return Defects(
        verification_failed={e: by_engine[e].verification_failed for e in by_engine},
        unverified={e: by_engine[e].unverified for e in by_engine},
        below_reference={e: by_engine[e].below_reference for e in by_engine},
        invalid_model={e: by_engine[e].invalid_model for e in by_engine},
        errored={e: by_engine[e].errored for e in by_engine},
        not_run={e: by_engine[e].not_run for e in by_engine},
        verification_marginal={e: by_engine[e].verification_marginal for e in by_engine},
        shape_flagged=sum(1 for d in shapes if not d.benign),
        trace_degraded=sum(trace_health(rows, e).degraded for e in engines),
    )


#: How the anytime aggregate is labelled for an fj + ls table. Named for the
#: exact pairing it is measured against rather than "solvers": that baseline is
#: CP-SAT's `fj` + `ls` subsolvers under `num_violation_ls`, the reference
#: implementation of the algorithm CBLS reimplements. A CP-SAT-at-defaults table
#: (#284) is labelled by `anytime_label` instead.
ANYTIME_LABEL = (
    "Anytime quality vs CP-SAT's fj + ls subsolvers under num_violation_ls "
    "(Primal Integral; shifted geometric mean is the primary ranking)"
)


def _names(instances: list[str], limit: int | None = 12) -> str:
    """Instance names, truncated with a count. `limit=None` lists them all."""
    if not instances:
        return "none"
    if limit is None or len(instances) <= limit:
        return ", ".join(instances)
    return ", ".join(instances[:limit]) + f", ... (+{len(instances) - limit} more)"


def headline_lines(
    rows: list[Scored], summaries: list[Summary], engines: tuple[str, ...] = ENGINES
) -> list[str]:
    """The parity-and-defects block that leads the comparison table's header.

    A compact form of the report: the counts, and the difference sets by name
    while they are short. The report file carries them in full.
    """
    parity = compare_feasibility(rows, engines)
    defects = collect_defects(rows, summaries, engines)
    shapes = cross_check_shapes(rows, engines)
    lines = [
        "# DEFECTS (a non-zero count here makes every number below it mean less):",
        "#   "
        + "  ".join(
            f"{name}={sum(counter.values())}"
            for name, counter in (
                ("verification_failed", defects.verification_failed),
                ("unverified", defects.unverified),
                ("below_reference", defects.below_reference),
                ("invalid_model", defects.invalid_model),
                ("errored", defects.errored),
                ("not_run", defects.not_run),
            )
        )
        + f"  shape_flagged={defects.shape_flagged}"
        + f"  trace_degraded={defects.trace_degraded}"
        + f"  (total {defects.total})",
        "#",
        "# FEASIBILITY PARITY:",
    ]
    lines += [
        f"#   {engine} reached feasibility on {parity.feasible[engine]}/{parity.roster_size} "
        f"roster instances"
        for engine in engines
    ]
    lines += [
        f"#   comparable on {len(parity.considered)}/{parity.roster_size} instances "
        f"(the rest are excluded: a row that never ran, was killed or was withheld "
        f"cannot answer the question)",
        f"#   agree on {parity.agreement}/{len(parity.considered)} "
        f"({len(parity.both_feasible)} both feasible, "
        f"{len(parity.neither_feasible)} neither)",
    ]
    for engine in engines:
        others = [e for e in engines if e != engine]
        lines.append(
            f"#   {engine} only ({len(parity.only[engine])}, i.e. not "
            f"{'/'.join(others)}): {_names(parity.only[engine])}"
        )
    flagged = [d for d in shapes if not d.benign]
    benign = [d for d in shapes if d.benign]
    lines += [
        "#",
        "# MODEL SHAPE (both engines must have solved the same program):",
        f"#   {len(shapes)} disagreement(s): {len(benign)} benign, {len(flagged)} flagged",
    ]
    lines += [f"#   benign: {d.instance} {d.kind} {d.counts} -- {d.explanation}" for d in benign]
    lines += [f"#   FLAGGED: {d.instance} {d.kind} {d.counts} -- {d.explanation}" for d in flagged]
    lines += ["#", "# TRACE HEALTH (denominator: rows the engine reported feasible):"]
    for engine in engines:
        health = trace_health(rows, engine)
        lines.append(
            f"#   {engine}: {health.healthy}/{health.reported_feasible} genuine profiles, "
            f"{health.degraded} degraded to a single end point, "
            f"{health.unrecorded} with no trace_source recorded"
        )
    lines.append("#")
    return lines


def _md_table(headers: list[str], body: list[list[str]]) -> list[str]:
    if not body:
        return []
    return ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"] + [
        "| " + " | ".join(cells) + " |" for cells in body
    ]


def _num(value: float, digits: int = 3) -> str:
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"


def _scope_banners(
    rows: list[Scored], summaries: list[Summary], parity: Parity, held_out: HeldOut | None
) -> list[str]:
    """The scope caveats the comparison table carries, for the report as well.

    A report renders as a page and is the artifact that travels, so a caveat that
    exists only in the CSV header is a caveat the reader quoting the report never
    sees -- and a partial roster, a half-finished run and an unverified one all
    produce a report that otherwise reads as a result.
    """
    banners: list[str] = []
    if held_out is not None and _is_held_out_table(rows, parity.roster_size, held_out):
        banners += [
            f"> **Held-out roster.** {parity.roster_size} of the {FULL_ROSTER_SIZE} MIPfeas "
            f"instances. The other {len(held_out.names)} are the instances settings were "
            f"tuned on, listed in `{held_out.path.name}` and left out so that no scored "
            f"instance was used for tuning: {', '.join(held_out.names)}.",
            "",
        ]
    elif parity.roster_size != FULL_ROSTER_SIZE:
        banners += [
            "> **WIRING CHECK, NOT A PUBLISHABLE RESULT.** The MIPfeas roster is "
            f"{FULL_ROSTER_SIZE} instances; this report covers {parity.roster_size}. "
            "These numbers are not comparable to a MIPfeas score, and the two engines' "
            "relative standing on a subset need not hold on the full roster.",
            "",
        ]
    short = [s for s in summaries if s.not_run]
    if short:
        banners += [
            "> **INCOMPLETE RUN** — every aggregate below covers only the jobs that ran: "
            + "; ".join(f"{s.engine}: {s.not_run} not run" for s in short)
            + ".",
            "",
        ]
    unchecked = sum(
        1
        for r in rows
        if r.status == PARITY_FEASIBLE and not r.withheld and r.verification != VERIFICATION_PASS
    )
    if unchecked:
        banners += [
            "> **SCORED WITH `--allow-unverified` — NOT A PUBLISHABLE RESULT.** "
            f"{unchecked} feasible row(s) are published with no independent verdict.",
            "",
        ]
    return banners


def _shape_section(
    rows: list[Scored], shapes: list[ShapeDisagreement], engines: tuple[str, ...]
) -> list[str]:
    """Section 4, with its own denominator.

    Like section 5 it states the set its counts are over, because without it a
    reader cannot tell "every instance agreed" from "one instance agreed and 232
    were never compared".
    """
    checked = cross_checked_instances(rows, engines)
    roster = {row.instance for row in rows}
    out = [
        "",
        "## 4. Model-shape cross-check",
        "",
        SHAPE_RULE,
        "",
        f"Cross-checked {len(checked)} of {len(roster)} instance(s): the rest carry no shape "
        "from at least one engine (a killed job, a job that never ran, or a runner that died "
        "before publishing one) and are reported `not_compared`, not `agree`.",
        "",
    ]
    if shapes:
        return out + _md_table(
            ["instance", "kind", "counts", "verdict", "explanation"],
            [
                [d.instance, d.kind, d.counts, "benign" if d.benign else "FLAGGED", d.explanation]
                for d in shapes
            ],
        )
    if checked:
        return [
            *out,
            f"Every one of the {len(checked)} cross-checked instance(s) reads the same shape "
            "from every reader.",
        ]
    # Zero comparisons get their own sentence: "every one agreed" over none is
    # how a run where every job was killed would assert that every instance agreed.
    return [*out, "No instance could be cross-checked: no pair of rows carried both shapes."]


#: Where the driver writes the machine record, relative to the results directory.
RUN_RECORD_FILENAME = "run_record.json"


def read_run_record(results_dir: Path) -> tuple[dict[str, object] | None, int]:
    """`(the last run's record, how many invocations the file holds)`.

    `run_record.json` carries one entry per invocation, because a resumed run is a
    second machine and a second concurrency. The last entry describes the run that
    finished the directory; the count is reported so a reader can see the results
    did not all come off one machine.
    """
    # Absent, truncated or corrupted all read as no record: the scorer must not
    # abort on a record that is only ever supplementary to the numbers.
    parsed = read_json_object(results_dir / RUN_RECORD_FILENAME)
    runs = parsed.get("runs") if parsed is not None else None
    if not isinstance(runs, list) or not runs:
        return None, 0
    last = runs[-1]
    return (last if isinstance(last, dict) else None), len(runs)


def _record_field(record: dict[str, object], *path: str) -> object:
    """`record[path[0]][path[1]]...`, or None as soon as a level is missing."""
    value: object = record
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _or_not_recorded(value: object) -> str:
    """A field the driver could not measure says so rather than printing `None`.

    Off Linux there is no `/proc/meminfo` and no `sched_getaffinity`, and
    `os.cpu_count()` may return None -- so these are legitimately absent. `cores |
    None` in a published table reads as a bug in the scorer rather than as a fact
    about the machine, which is the opposite of what this section is for.
    """
    return "not recorded" if value is None else str(value)


def _format_memory(kib: object) -> str:
    """Total memory, as GiB.

    `float` as well as `int`, because a record that round-tripped through JSON in
    anything but this driver can carry `16777216.0`, a number the run did measure.
    `bool` is excluded explicitly: it is an `int` in Python, and `True` would
    render "0.0 GiB".
    """
    if isinstance(kib, bool) or not isinstance(kib, (int, float)):
        return "not recorded"
    return f"{kib / 1024 / 1024:.1f} GiB"


def _format_concurrency(record: dict[str, object]) -> str:
    """The one thing a wall-clock-limited comparison cannot be read without."""
    jobs = _record_field(record, "concurrency", "jobs")
    large = _record_field(record, "concurrency", "large_instance_jobs")
    workers = _record_field(record, "concurrency", "cpsat_workers")
    cap = _record_field(record, "concurrency", "mem_limit_gb")
    if jobs is None and large is None and workers is None and cap is None:
        return "not recorded"
    # Per field, not all-or-nothing: a partial record must not print a literal
    # `None` into the published table for the one field criterion 4 names, and a
    # record carrying only the memory cap must not discard it as "not recorded".
    # 0 is CP-SAT at its defaults (#284): its own worker count, per row.
    cpsat = (
        "CP-SAT at its defaults (workers per row)"
        if workers == 0
        else f"CP-SAT {_or_not_recorded(workers)} worker(s)"
    )
    return (
        f"**{_or_not_recorded(jobs)} job(s) at a time**, "
        f"large instances {_or_not_recorded(large)} at a time, "
        f"{cpsat}, " + (f"address-space cap {cap} GB" if cap else "no address-space cap")
    )


def run_record_section(record: dict[str, object] | None, run_count: int) -> list[str]:
    """Section 8: what produced these numbers, beyond the code that ran.

    A budgeted comparison is a statement about a machine as much as about an
    algorithm -- the same roster on half the cores, or four-up instead of one-up,
    is a different measurement. The driver writes the record; this quotes it into
    the published report so a reader does not have to be handed the results
    directory to see it.
    """
    out = ["## 8. Machine and run record", ""]
    if record is None:
        out += [
            "**No machine record was written beside these results**, so the host, the "
            f"core count and -- most consequentially -- the concurrency this "
            "wall-clock-limited run used are unknown. A table in that state is an "
            "anecdote rather than a measurement. The driver writes "
            f"`{RUN_RECORD_FILENAME}` into the results directory; a directory without "
            "one predates that or was filled by something else.",
            "",
        ]
        return out

    cores = _record_field(record, "machine", "cpu_count")
    affinity = _record_field(record, "machine", "cpu_affinity")
    pinned = _record_field(record, "references", "pinned")
    solution_file = _record_field(record, "references", "solution_file")
    reference_sha = (
        pinned.get(solution_file)
        if isinstance(pinned, dict) and isinstance(solution_file, str)
        else None
    )
    versions = [
        f"{label} {value}"
        for label, value in (
            ("ortools", _record_field(record, "versions", "ortools")),
            ("PySCIPOpt", _record_field(record, "versions", "pyscipopt")),
            ("Python", _record_field(record, "versions", "python")),
        )
        if value is not None
    ]
    budget = record.get("budget_seconds")
    rows = [
        ["host", _or_not_recorded(_record_field(record, "machine", "host"))],
        ["platform", _or_not_recorded(_record_field(record, "machine", "platform"))],
        [
            "cores",
            f"{cores} ({affinity} available to the process)"
            if cores is not None and affinity is not None
            else _or_not_recorded(cores),
        ],
        ["memory", _format_memory(_record_field(record, "machine", "memory_total_kib"))],
        ["concurrency", _format_concurrency(record)],
        [
            "budget",
            f"{budget}s per instance-engine pair" if budget is not None else "not recorded",
        ],
        ["engine commit", _or_not_recorded(_record_field(record, "versions", "engine_commit"))],
        ["solver versions", ", ".join(versions) if versions else "not recorded"],
        [
            "reference file",
            f"`{solution_file}` (sha256 {str(reference_sha)[:16]})"
            if reference_sha
            else "not recorded",
        ],
        ["started", _or_not_recorded(record.get("started_at"))],
        ["finished", str(record.get("finished_at") or "did not finish")],
        ["status", _or_not_recorded(record.get("status"))],
    ]
    checked = _record_field(record, "run", "preconditions_checked")
    if checked is False:
        # The run was made with --skip-preconditions, so the pinned hashes quoted
        # above were never checked against the files on disk and the baseline was
        # never preflighted. That is the difference between a measurement and an
        # anecdote, and it belongs in the artifact rather than in lost scrollback.
        rows.append(["preconditions", "**NOT CHECKED** (--skip-preconditions): not publishable"])
    elif checked is None:
        # Three states, not two. `is False` alone would fail OPEN on an absent key:
        # a record written by an older driver, or by anything else, would render
        # exactly like a properly-checked run. Absence is not a passing check.
        rows.append(["preconditions", "not recorded -- this record does not say either way"])
    out += _md_table(["field", "value"], rows)
    out.append("")
    if _record_field(record, "outcome", "jobs_run") == 0:
        out += [
            "**This invocation ran no jobs** -- it resumed a directory that was already "
            "complete. The machine and concurrency above are therefore the ones that "
            "resumed it, not necessarily the ones that produced the rows; read the "
            f"earlier entries in `{RUN_RECORD_FILENAME}` for those.",
            "",
        ]
    if run_count > 1:
        out += [
            f"`{RUN_RECORD_FILENAME}` holds **{run_count} invocations**: this directory "
            "was resumed, so the rows in it were not all produced under the record "
            "above. Read the file for the earlier ones.",
            "",
        ]
    return out


def render_report(
    rows: list[Scored],
    summaries: list[Summary],
    budget: float,
    roster_path: Path,
    table_path: Path,
    engines: tuple[str, ...] = ENGINES,
    run_record: dict[str, object] | None = None,
    run_count: int = 0,
    held_out: HeldOut | None = None,
) -> str:
    """The parity report that is published beside the comparison table.

    Everything the re-scoped correctness sweep is for, in the order a reader
    needs it: defects first, then who reached feasibility where, then the
    cross-checks that say the two engines were asked the same question, and only
    then the anytime score the benchmark also carries.
    """
    parity = compare_feasibility(rows, engines)
    defects = collect_defects(rows, summaries, engines)
    shapes = cross_check_shapes(rows, engines)
    failures = job_failures(rows)

    out: list[str] = [
        "# MIPfeas parity report",
        "",
        f"Roster {_roster_label(roster_path, rows, parity.roster_size, held_out, '`')}, "
        f"{budget}s per instance-engine pair. Table: `{table_path.name}`.",
        "",
        *_baseline_paragraph(rows),
        "",
        f"Versions: {versions_line(rows)}.",
        "",
    ]
    out += _scope_banners(rows, summaries, parity, held_out)
    out += [
        "## 1. Defects",
        "",
    ]
    defect_rows = [
        [name, *[str(counter.get(e, 0)) for e in engines], str(sum(counter.values()))]
        for name, counter in (
            ("verification_failed", defects.verification_failed),
            ("unverified", defects.unverified),
            ("below_reference", defects.below_reference),
            ("invalid_model", defects.invalid_model),
            ("errored", defects.errored),
            ("not_run", defects.not_run),
        )
    ]
    defect_rows.append(["shape_flagged", *["-" for _ in engines], str(defects.shape_flagged)])
    defect_rows.append(["trace_degraded", *["-" for _ in engines], str(defects.trace_degraded)])
    out += _md_table(["counter", *engines, "total"], defect_rows)
    out += [
        "",
        f"**{defects.total} defect finding(s) in this run.**"
        if defects.total
        else "**No defect findings in this run.**",
        "",
        "`verification_marginal` is not a defect and is not counted above: "
        + ", ".join(f"{e}={defects.verification_marginal.get(e, 0)}" for e in engines)
        + ".",
        "",
        "## 2. Feasibility parity",
        "",
    ]
    out += _md_table(
        ["engine", "feasible", "of roster"],
        [[e, str(parity.feasible[e]), str(parity.roster_size)] for e in engines],
    )
    out += [
        "",
        f"Comparable on **{len(parity.considered)} of {parity.roster_size}** instances -- "
        "the denominator for every set below. An instance drops out when either "
        "engine's row never ran, did not search, or had its solution withheld: such a "
        "row cannot say whether feasibility was reached.",
        "",
        f"- Agreement: **{parity.agreement}/{len(parity.considered)}** "
        f"({len(parity.both_feasible)} both feasible, {len(parity.neither_feasible)} neither).",
    ]
    for engine in engines:
        others = "/".join(e for e in engines if e != engine)
        out.append(
            f"- **{engine} only** ({len(parity.only[engine])}) -- feasible for {engine}, "
            f"not for {others}: {_names(parity.only[engine], limit=None)}"
        )
    out += [
        "",
        f"Both feasible ({len(parity.both_feasible)}): {_names(parity.both_feasible, limit=None)}",
        "",
        f"Neither feasible ({len(parity.neither_feasible)}): "
        f"{_names(parity.neither_feasible, limit=None)}",
        "",
    ]
    if parity.excluded:
        out += ["Excluded from the parity sets:", ""]
        out += _md_table(
            ["instance", "engine", "why"], [[i, e, why] for i, e, why in parity.excluded]
        )
        out.append("")
    out += ["## 3. Job failures", ""]
    if failures:
        out += _md_table(
            ["instance", "engine", "kind", "reason"],
            [[f.instance, f.engine, f.kind, f.reason] for f in failures],
        )
    else:
        out.append("No job failed and no solution was refused.")
    out += _shape_section(rows, shapes, engines)
    out += ["", "## 5. Trace health", ""]
    out += _md_table(
        ["engine", "genuine", "of which single-point", "degraded", "unrecorded", "denominator"],
        [
            [
                h.engine,
                str(h.healthy),
                str(h.single_point),
                str(h.degraded),
                str(h.unrecorded),
                str(h.reported_feasible),
            ]
            for h in (trace_health(rows, e) for e in engines)
        ],
    )
    out += [
        "",
        "Denominator: rows the engine **reported feasible** -- including any whose "
        "objective was later withheld, which section 2 excludes, so this count can "
        "exceed the feasible count there. The profile exists either way, and its "
        "health is a fact about the harness rather than about the verdict. A run that "
        "found nothing has no incumbent profile to have, so it is not counted here. A "
        "single-point column counts genuine profiles that nonetheless record at most one "
        "incumbent: not a defect (one improvement is one improvement), but a run where it is "
        "most of the denominator is one to look at before quoting the anytime aggregate. A "
        "degraded row is one whose profile collapsed to the final objective alone -- a "
        "harness condition (a changed log format, a callback that stopped firing), not "
        "a search result, and it scores near the no-solution penalty either way.",
        "",
    ]
    named: list[str] = []
    for engine in engines:
        health = trace_health(rows, engine)
        if health.degraded_instances:
            named.append(f"- {engine} degraded: {_names(health.degraded_instances, limit=None)}")
        if health.unrecorded_instances:
            named.append(
                f"- {engine} with no `trace_source` recorded: "
                f"{_names(health.unrecorded_instances, limit=None)}"
            )
    out += [*named, ""] if named else []
    out += [f"## 6. {anytime_label(rows)}", ""]
    out += _md_table(
        ["engine", "sgm", "mean", "median", "iqr", "scored"],
        [
            [
                s.engine,
                _num(s.shifted_geomean, 4),
                _num(s.arithmetic_mean, 4),
                _num(s.median, 4),
                f"[{_num(s.q1, 4)}, {_num(s.q3, 4)}]",
                str(s.scored),
            ]
            for s in summaries
        ],
    )
    out += [
        "",
        "Lower is better; the Primal Integral runs from 0 (optimal immediately) to 2 "
        "(never feasible) and is budget-relative, so this is comparable only to "
        "another table scored at the same budget. `scored` excludes rows that never "
        "ran and rows whose objective was withheld. It does **not** exclude a job the "
        "driver killed or a model the baseline rejected: those score the full "
        "no-solution penalty of 2.0 here, where section 2 leaves them out entirely. "
        "The two sections answer different questions -- parity asks who reached "
        "feasibility, the aggregate asks what a run of this budget delivered -- and "
        "the defect counters in section 1 are where such a row is meant to be read.",
        "",
        "## 7. Where the time went",
        "",
    ]
    timings = [timing_summary(rows, e, budget) for e in engines]
    out += _md_table(
        ["engine", "setup measured", "setup median", "setup max", "max / budget", "overruns"],
        [
            [
                t.engine,
                f"{t.setup_measured}/{t.searched}",
                _num(t.setup_median),
                f"{_num(t.setup_max)} ({t.setup_max_instance})" if t.setup_measured else "n/a",
                f"{_num(100 * t.setup_max_budget_share, 1)}%" if t.setup_measured else "n/a",
                f"{t.overruns} (max +{_num(t.overrun_max)}s on {t.overrun_max_instance})"
                if t.overruns
                else "0",
            ]
            for t in timings
        ],
    )
    out += [
        "",
        "Two different effects, kept in two columns because a single wall-clock "
        "number cannot tell them apart:",
        "",
        "- **setup** (`setup_seconds`) is instance read + model build + bound "
        "propagation. It happens before the solve bracket, so no table this harness has "
        "published has ever measured it; it is not charged against the search, but it is "
        "charged against the wall clock a run has to be scheduled for.",
        "- **overrun** is `solve_seconds` past the budget. Search initialisation is "
        "not bounded by the deadline, so the first batch of a large model runs to "
        "completion whatever the clock says. A row can overrun with a negligible "
        "setup time and vice versa.",
        "",
    ]
    if all(t.setup_measured == 0 for t in timings):
        out.append(
            "**No setup time was recorded in this results directory**, so no magnitude "
            "for it is stated here. Only the mechanism above is reported. Re-run with "
            "runners that record `setup_seconds` to measure it."
        )
    elif any(t.setup_measured < t.searched for t in timings):
        out.append(
            "Some rows recorded no setup time (a results directory written before the "
            "runners measured it). The figures above cover only the rows that did, and "
            "the `setup measured` column states how many that is."
        )
    out.append("")
    out += run_record_section(run_record, run_count)
    return "\n".join(out) + "\n"


def read_roster(path: Path) -> list[tuple[str, float, str]]:
    """The roster, refusing a repeated instance.

    A duplicate line double-counts the instance in every aggregate and makes the
    two published artifacts disagree about the roster size: the CSV derives it as
    `len(rows) // len(summaries)` and the report as the number of distinct
    instances. Neither is wrong given the input; the input is.
    """
    with open(path, newline="") as fh:
        entries = [
            (row["instance"], float(row["reference_value"]), row["reference_kind"])
            for row in csv.DictReader(fh)
        ]
    names = [name for name, _, _ in entries]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{path} repeats {', '.join(repeated)}; a roster names each instance once")
    return entries


class HeldOut(NamedTuple):
    """The full-roster instances a table leaves out because settings were tuned on them.

    A campaign that tunes on some MIPfeas instances and reports the rest scores a
    roster that is short of FULL_ROSTER_SIZE by design (#255). Without a name for
    that shape, the table is stamped a wiring check, which it is not.
    """

    path: Path
    names: tuple[str, ...]


def read_held_out(path: Path) -> HeldOut:
    """Instance names, one per line; blank lines and `#` comments are skipped."""
    names = [
        line.split("#", 1)[0].strip()
        for line in path.read_text().splitlines()
        if line.split("#", 1)[0].strip()
    ]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{path} repeats {', '.join(repeated)}")
    return HeldOut(path, tuple(names))


def held_out_problems(full_roster: list[str], held_out: HeldOut) -> list[str]:
    """Why `held_out` cannot be subtracted from `full_roster`, if it cannot.

    The scored roster is derived, never supplied: the full roster minus the held-out
    names. So the held-out list must be non-empty and drawn from a roster of
    FULL_ROSTER_SIZE -- the same test that makes a table a full one -- and then the
    label is true by construction. A hand-made complement roster could swap in
    instances from outside MIPfeas and keep the count.
    """
    problems: list[str] = []
    if not held_out.names:
        problems.append(f"{held_out.path} names no instance")
    if len(full_roster) != FULL_ROSTER_SIZE:
        problems.append(
            f"--held-out subtracts from the full MIPfeas roster of {FULL_ROSTER_SIZE} "
            f"instances; the roster has {len(full_roster)}"
        )
    unknown = sorted(set(held_out.names) - set(full_roster))
    if unknown:
        problems.append(f"{held_out.path} names instances outside the roster: {', '.join(unknown)}")
    return problems


def _is_held_out_table(rows: list[Scored], instances: int, held_out: HeldOut | None) -> bool:
    """Whether the scored rows are the full roster minus exactly the held-out names.

    The count alone would stamp "no scored instance was used for tuning" on rows
    that score a tuned instance, so the names must also be absent from the rows.
    """
    return (
        held_out is not None
        and bool(held_out.names)
        and instances + len(held_out.names) == FULL_ROSTER_SIZE
        and set(held_out.names).isdisjoint(r.instance for r in rows)
    )


def non_default_arm_problem(rows: list[Scored], instances: int) -> str | None:
    """Why a full-roster table may not be scored from these rows, or None.

    A non-default arm may never write the published table (dev/benchmarks.md);
    the driver refuses one only by the roster's file name, and a direct
    `cbls_mipfeas` run is not checked at all (#437). `config_string` drops every
    TUNABLE_DEFAULTS key at its default, so any such key left in a cell is a
    non-default arm. The ENGINE_FLAG_DEFAULTS flags stay in the cell, so every
    cbls row must read its default (#438).
    A held-out table is exempt: it is where a tuned arm is reported.
    """
    if instances != FULL_ROSTER_SIZE:
        return None
    keys = [key for key in TUNABLE_DEFAULTS if _config_value(rows, "cbls", key) is not None]
    keys += [
        key
        for key, default in ENGINE_FLAG_DEFAULTS.items()
        if any(_row_off_default(row, key, default) for row in rows if row.engine == "cbls")
    ]
    if not keys:
        return None
    return (
        f"the cbls rows carry non-default or unrecorded engine knobs ({', '.join(keys)}) "
        f"on the full {FULL_ROSTER_SIZE}-instance roster: a non-default arm may not produce the "
        "published comparison table. Score the arm on a subset roster, or report a "
        "tuned arm with --held-out"
    )


def _row_off_default(row: Scored, key: str, default: bool | float) -> bool:
    """Whether one cbls row ran `key` off its default, or cannot say so.

    Every row is checked, not the first that states the key: a killed row's default
    arm must not vouch for completed rows that ran another. A completed row's cell
    must carry the key (a missing `objective_tie_break` is off); a killed row's arm
    records only some flags (`run_benchmark.py`'s `arm_keys`), so it counts only for
    a key it states, and for `objective_tie_break`, which `arm_keys` always states
    and `config_string` drops when off. A row with neither cell nor arm says nothing.
    """
    if row.config:
        return not _is_cell_default(_row_config_value(row, key), default)
    if not row.arm_config:
        return False
    value = _row_config_value(row, key)
    if value is None:
        return key == "objective_tie_break"
    return not _is_cell_default(value, default)


def _is_cell_default(value: str | None, default: bool | float) -> bool:
    """Whether a config-cell value is `default`; numbers compare as numbers, so
    `inf_clamp=1e7` and `inf_clamp=10000000.0` agree."""
    if value is None:
        return False
    if isinstance(default, bool):
        return value == str(default)
    try:
        return float(value) == default
    except ValueError:
        return False


def _roster_label(
    roster_path: Path,
    rows: list[Scored],
    instances: int,
    held_out: HeldOut | None,
    quote: str = "",
) -> str:
    """The roster a table scored, named so the count is true of the named file.

    `quote` wraps each file name: the report renders them as code, the CSV header
    as plain text.
    """
    roster = f"{quote}{roster_path.name}{quote}"
    if _is_held_out_table(rows, instances, held_out):
        assert held_out is not None
        return (
            f"{roster} minus {quote}{held_out.path.name}{quote} "
            f"({instances} of {FULL_ROSTER_SIZE} instances)"
        )
    return f"{roster} ({instances} instances)"


def _config_value(rows: list[Scored], engine: str, key: str) -> str | None:
    """The value `key` took in `engine`'s rows, or None when no row records it.

    A killed row has no config cell but records its arm (`arm_config`), so a
    table whose rows of one engine were all killed still states their mode.
    """
    for row in rows:
        value = _row_config_value(row, key) if row.engine == engine else None
        if value is not None:
            return value
    return None


def _row_config_value(row: Scored, key: str) -> str | None:
    """The value `key` took in one row's config cell, or in its arm if it was killed."""
    for part in (row.config or row.arm_config).split(";"):
        name, _, value = part.partition("=")
        if name == key:
            return value
    return None


def _cpu_line(rows: list[Scored]) -> str:
    """Per-solve CPU, as the rows themselves record it.

    Read back off the rows for the same reason `_tolerance_line` is: a table has
    to state what its OWN run did, since the runner takes `--threads`, and the
    sentence sits in the artifact that travels, next to the claim that these
    numbers are not comparable to a published MIPfeas entry.
    `check_uniform_configuration` has already refused a mixture, so one
    value per engine is all there can be.
    """

    def phrase(value: str | None, engine: str, unit: str) -> str:
        if value is None:
            return f"{engine} (not recorded)"
        return f"{engine} {value} {unit}" + ("" if value == "1" else "s")

    threads = _config_value(rows, "cbls", "threads")
    if cpsat_at_defaults(rows):
        return f"{phrase(threads, 'CBLS', 'thread')}, {baseline_phrase(rows)}"
    workers = _config_value(rows, "cpsat", "workers")
    return f"{phrase(threads, 'CBLS', 'thread')}, {phrase(workers, 'CP-SAT', 'worker')}"


def _baseline_paragraph(rows: list[Scored]) -> list[str]:
    """The report's statement of what CBLS is compared against, per the rows."""
    if not cpsat_at_defaults(rows):
        return [
            "CBLS against CP-SAT restricted to its `fj` + `ls` subsolvers under",
            "`num_violation_ls` -- the reference implementation of the same jump-based",
            "algorithm. This is a correctness-and-parity sweep against that one worker",
            "pairing, not a claim about CP-SAT at its defaults (the baseline since",
            "2026-11-01, #255).",
        ]
    return [
        f"CBLS against {baseline_phrase(rows)}: CP-SAT as it ships, full portfolio,",
        "unpinned. Every comparison solver runs at its own defaults (Simon,",
        "2026-11-01, #255); threads, CPU and wall time are recorded per row in the",
        "table, not evened out.",
    ]


def cpsat_at_defaults(rows: list[Scored]) -> bool:
    """Whether the CP-SAT rows ran at its default parameters (`workers=0`, #284).

    `check_uniform_configuration` has already refused a table mixing the two
    modes: their config cells differ in `workers` and `parameters`.
    """
    return _config_value(rows, "cpsat", "workers") == "0"


def baseline_phrase(rows: list[Scored]) -> str:
    """The baseline as this table's own CP-SAT rows ran it (Simon, 2026-11-01, #255)."""
    if not cpsat_at_defaults(rows):
        return "CP-SAT restricted to its fj + ls workers"
    started = sorted(
        {r.threads_used for r in rows if r.engine == "cpsat" and r.threads_used is not None}
    )
    count = f"{started[0]} workers started" if len(started) == 1 else "workers not recorded"
    return f"CP-SAT at its default parameters (presolve on, {count})"


def versions_line(rows: list[Scored]) -> str:
    """Each engine's build, as its rows record it: CBLS's commit, OR-Tools' version.

    Rows that record no build are skipped: the driver writes a killed job's row
    itself, without one, and "unknown" beside the real build would read as a
    second build.
    """
    parts = []
    for engine, label in (("cbls", "CBLS commit"), ("cpsat", "OR-Tools")):
        seen = sorted(
            {
                r.provenance
                for r in rows
                if r.engine == engine and r.provenance not in ("unknown", "n/a")
            }
        )
        parts.append(f"{label} {', '.join(seen) if seen else 'not recorded'}")
    return "; ".join(parts)


def anytime_label(rows: list[Scored]) -> str:
    """`ANYTIME_LABEL`, or its CP-SAT-at-defaults counterpart for such a table."""
    if not cpsat_at_defaults(rows):
        return ANYTIME_LABEL
    return (
        "Anytime quality vs CP-SAT at its default parameters "
        "(Primal Integral; shifted geometric mean is the primary ranking)"
    )


def _tolerance_line(rows: list[Scored]) -> str:
    """The tolerance set the verdicts were reached under, as the verdicts record it.

    Read back off the rows rather than restated here: a table must quote the
    thresholds its own verdicts used, not the ones this scorer was written
    against. `check_uniform_configuration` has already refused a mixture.
    """
    for row in rows:
        if row.verification_tolerances:
            return row.verification_tolerances
    return "none recorded (no row carried a verdict)"


def shape_notes_by_instance(
    rows: list[Scored], engines: tuple[str, ...] = ENGINES
) -> dict[str, str]:
    """Per-instance cell for the table's `shape_agreement` column.

    `agree` where every reader read the same program, `benign:<kind>` where the
    stated rule accounts for the difference, `FLAGGED:<kind>` where it does not,
    and `not_compared` where no comparison was possible -- a killed job, a job
    that never ran, or a runner that died before publishing its shape. That last
    case must not read `agree`, which would assert the benchmark's admission
    ground from an instance nobody had looked at.
    """
    checked = cross_checked_instances(rows, engines)
    notes: dict[str, str] = {
        r.instance: ("agree" if r.instance in checked else "not_compared") for r in rows
    }
    for disagreement in cross_check_shapes(rows, engines):
        prefix = "benign" if disagreement.benign else "FLAGGED"
        notes[disagreement.instance] = f"{prefix}:{disagreement.kind}"
    return notes


def _failure_reason(row: Scored) -> str:
    """The one-cell reason this row is not an ordinary search result.

    Empty for a row that searched and was accepted. Published from what the
    driver and the verifier record, so a dead job does not reach the table as a
    blank (issue #139).
    """
    if row.status not in SEARCHED_STATUSES:
        return f"{row.status}: {row.message}" if row.message else row.status
    if row.verification in (VERIFICATION_FAIL, "error"):
        detail = row.verification_reason or "no reason recorded"
        return f"verification {row.verification}: {detail}"
    if row.withheld:
        return f"withheld: {row.verification_reason or row.verification}"
    if row.beats_reference:
        return "better than the reference: the run scores 2"
    return ""


#: The columns of `comparison.csv`, after its `#` header block.
COMPARISON_COLUMNS = (
    "instance",
    "engine",
    "status",
    "objective",
    "reference_value",
    "reference_kind",
    "final_gap",
    "below_reference",
    "primal_integral",
    "solve_seconds",
    "setup_seconds",
    "threads_used",
    "driver_wall_seconds",
    "driver_cpu_seconds",
    "cpu_wall_ratio",
    "n_vars",
    "n_cons",
    "n_free_cons",
    "shape_agreement",
    "peak_rss_kib",
    "n_clamped_bounds",
    "n_unbounded_columns",
    "n_bounds_tightened",
    "trace_source",
    "solver_status",
    "verification",
    "verification_reason",
    "verification_marginal",
    "verification_row_tolerance",
    "verification_loosest_row",
    "failure_reason",
    "provenance",
    "config",
)


def _blank[T](value: T | None, render: Callable[[T], object] = lambda v: v) -> object:
    """A cell that is empty when nothing was recorded, rather than "None"."""
    return "" if value is None else render(value)


def write_comparison(
    path: Path,
    rows: list[Scored],
    summaries: list[Summary],
    budget: float,
    roster_path: Path,
    held_out: HeldOut | None = None,
) -> None:
    if cpsat_at_defaults(rows):
        baseline = [
            "# MIPfeas comparison: CBLS vs CP-SAT at its default parameters.",
            "#",
            f"# The baseline is {baseline_phrase(rows)}:",
            "# CP-SAT as it ships, full portfolio, unpinned. Every comparison solver runs",
            "# at its own defaults (Simon, 2026-11-01, #255); the threads_used, driver_*",
            "# and cpu_wall_ratio columns record what each row actually got.",
        ]
    else:
        baseline = [
            "# MIPfeas comparison: CBLS vs CP-SAT's violation_ls worker.",
            "#",
            "# This is an IMPLEMENTATION SANITY CHECK, not a MIP-competitiveness claim.",
            "# The only baseline is CP-SAT restricted to its fj + ls workers — the reference",
            "# implementation of the same jump-based algorithm CBLS reimplements. This table",
            "# makes no claim about CP-SAT at its defaults, the campaign's baseline since",
            "# 2026-11-01 (#255). A gap in either direction is informative about the",
            "# reimplementation.",
        ]
    header = [
        *baseline,
        f"# Versions: {versions_line(rows)}.",
        "#",
        "# Roster:  "
        + _roster_label(roster_path, rows, len(rows) // max(len(summaries), 1), held_out),
        f"# Budget:  {budget}s per instance-solver pair — the budget this table was scored at.",
        "#          Primal Integrals are budget-relative, so a table is comparable only",
        "#          to another scored at the same budget.",
        "# Metric:  Primal Integral over the budget, in [0, 2]; lower is better.",
        "#          0 = optimal immediately, 2 = never feasible. Penalty of an incumbent",
        "#          x: (x - ref) / max(|x|, |ref|, 1) to 6 decimals, as MIPfeas's own",
        "#          create_primalintegral.py; 1 across a sign change, 2 for the whole",
        "#          run if any incumbent is better than the reference.",
        "#",
        "# Verified: every row reported feasible was checked against the ORIGINAL instance",
        "#          file by benchmarks/mipfeas/verify_solution.py, which reads it with SCIP",
        "#          -- a reader neither engine uses, so a shared reader defect cannot cancel",
        "#          out. Row activities, variable bounds, integrality and the objective are",
        "#          all re-derived there. A row that fails, or that carries no verdict,",
        "#          publishes no objective and no Primal Integral and is left out of the",
        "#          aggregates; the verification / verification_reason columns say why.",
        "#          A `marginal` pass came within 10% of a tolerance: a flag, not a failure.",
        f"#          Tolerances: {_tolerance_line(rows)}",
        "#",
        "# NOT a MIPfeas leaderboard entry: the published MIPfeas runs give each",
        f"# solver 24 threads; this one gives {_cpu_line(rows)}.",
        "# These numbers are comparable to each other and never to one from",
        "# plato.asu.edu or the GAMS blog.",
        "#",
    ]
    instances = len(rows) // max(len(summaries), 1)
    partial = [s for s in summaries if s.not_run]
    if partial:
        # Fires independently of the wiring-check banner: a *full* roster with half
        # its jobs unfinished would otherwise read as a clean result, with the
        # shortfall visible only in a stderr warning nobody sees months later.
        header += [
            "# *** INCOMPLETE RUN — AGGREGATES COVER ONLY THE JOBS THAT RAN ***",
            "# " + "; ".join(f"{s.engine}: {s.not_run} of {instances} not run" for s in partial),
            "#",
        ]
    unverified_published = [
        r
        for r in rows
        if r.status == "feasible" and not r.withheld and r.verification != VERIFICATION_PASS
    ]
    if unverified_published:
        # The "Verified:" note above is unconditional, and --allow-unverified makes
        # it untrue for these rows while leaving them in the aggregates. Banner it
        # for the same reason a partial roster is bannered: the per-row column is
        # not what a reader quoting this table will look at.
        header += [
            "# *** SCORED WITH --allow-unverified — NOT A PUBLISHABLE RESULT ***",
            f"# {len(unverified_published)} feasible row(s) are published with no independent",
            "# verdict; the 'Verified:' note above does not hold for them.",
            "#",
        ]
    if held_out is not None and _is_held_out_table(rows, instances, held_out):
        header += [
            f"# HELD-OUT ROSTER: {instances} of the {FULL_ROSTER_SIZE} MIPfeas instances.",
            f"# The other {len(held_out.names)}, listed in {held_out.path.name}, are the",
            "# instances settings were tuned on, left out so that no scored instance",
            "# was used for tuning.",
            "#",
        ]
    elif instances != FULL_ROSTER_SIZE:
        # The budget is not part of this test (#126): the budget to score at is a
        # choice the run makes and the header records, so a full roster at any one
        # budget is a result. A partial roster is a wiring check at every budget.
        header += [
            "# *** WIRING CHECK, NOT A PUBLISHABLE RESULT ***",
            f"# The MIPfeas roster is {FULL_ROSTER_SIZE} instances; this table used {instances}.",
            "# These numbers are not comparable to a MIPfeas score, and the two engines'",
            "# relative standing on a subset need not hold on the full roster.",
            "#",
        ]
    # Parity and defects lead, the anytime score follows. The re-scoped run is a
    # correctness sweep, and a reader quoting this file reads the header.
    header += headline_lines(rows, summaries)
    header.append(f"# {anytime_label(rows)}:")
    for s in summaries:
        header.append(
            f"#   {s.engine:<6} sgm={s.shifted_geomean:.4f} mean={s.arithmetic_mean:.4f} "
            f"median={s.median:.4f} iqr=[{s.q1:.4f},{s.q3:.4f}] "
            f"feasible={s.feasible}/{s.scored} matched_reference={s.matched_reference} "
            f"invalid_model={s.invalid_model} errored={s.errored} "
            f"below_reference={s.below_reference} verification_failed={s.verification_failed} "
            f"unverified={s.unverified} verification_marginal={s.verification_marginal} "
            f"not_run={s.not_run}"
        )
    header.append("#")

    # One lookup per instance rather than per row: the cross-check is a
    # property of the pair, and both of an instance's rows carry its verdict.
    shape_notes = shape_notes_by_instance(rows)
    table = csv_text(
        [
            COMPARISON_COLUMNS,
            *(
                [
                    r.instance,
                    r.engine,
                    r.status,
                    _blank(r.objective, repr),
                    repr(r.reference_value),
                    r.reference_kind,
                    f"{r.final_gap:.6g}",
                    int(r.below_reference),
                    f"{r.primal_integral:.6g}",
                    _blank(r.solve_seconds, "{:.4f}".format),
                    _blank(r.setup_seconds, "{:.4f}".format),
                    _blank(r.threads_used),
                    _blank(r.driver_wall_seconds, "{:.4f}".format),
                    _blank(r.driver_cpu_seconds, "{:.4f}".format),
                    _blank(r.cpu_wall_ratio, "{:.3f}".format),
                    _blank(r.n_vars),
                    _blank(r.n_cons),
                    _blank(r.n_free_cons),
                    shape_notes[r.instance],
                    _blank(r.peak_rss_kib),
                    _blank(r.n_clamped_bounds),
                    _blank(r.n_unbounded_columns),
                    _blank(r.n_bounds_tightened),
                    r.trace_source,
                    r.solver_status,
                    r.verification,
                    r.verification_reason,
                    int(r.verification_marginal),
                    _blank(r.verification_row_tolerance, repr),
                    r.verification_loosest_row,
                    _failure_reason(r),
                    r.provenance,
                    r.config,
                ]
                for r in rows
            ),
        ]
    )
    # Temp-then-rename, like the C++ runners: `open(path, "w")` would truncate
    # before a single row is written, so a job killed mid-write would leave a
    # header and nothing else in place of the previous table, at exit 0.
    atomic_write(path, "\n".join(header) + "\n" + table)


# ---------------------------------------------------------------------------
# The three-arm table (#321): how much of the gap to CP-SAT at its defaults is its
# presolve, LP and tree search, and how much its local search. A second CP-SAT
# directory beside the usual two; the defaults arm stays the headline (#255).

#: The fj + ls rows' engine name in this table. On disk they are `cpsat/` rows of
#: their own results directory, which is what the driver writes.
LS_ARM = "cpsat-fj-ls"
THREE_ARMS = ("cbls", LS_ARM, "cpsat")
THREE_ARM_LABELS = {"cbls": "cbls", LS_ARM: "CP-SAT fj+ls", "cpsat": "CP-SAT defaults"}


def score_ls_arm(
    roster: list[tuple[str, float, str]],
    ls_dir: Path,
    budget: float,
    require_verification: bool,
) -> list[Scored]:
    """The fj + ls directory's `cpsat/` rows, named as their own arm."""
    rows = [
        score_instance(
            name, "cpsat", value, kind, ls_dir, budget, require_verification=require_verification
        )
        for name, value, kind in roster
    ]
    check_uniform_configuration(rows)
    return [row._replace(engine=LS_ARM) for row in rows]


def _arm_builds(rows: list[Scored], arm: str) -> list[str]:
    """The builds one arm's rows record; killed rows record none (`versions_line`)."""
    return sorted(
        {r.provenance for r in rows if r.engine == arm and r.provenance not in ("unknown", "n/a")}
    )


def three_arm_problems(rows: list[Scored]) -> list[str]:
    """Why these rows may not become a three-arm table; empty when they may.

    Stricter than the two-arm table, which warns and scores what it has: this one
    exists to be quoted, and its three columns must run the same instances at one
    seed, the two CP-SAT arms what they are labelled, and at one OR-Tools build, or
    the difference between them is not the difference it claims to be. A row the
    independent check rejected is the one exception: it is counted in its own
    column and left out of its arm's aggregates, and the scorer exits non-zero.
    """
    problems = []
    # CP-SAT at its defaults records `seed: None` by design: it keeps its own.
    seeds = {arm: _config_value(rows, arm, "seed") for arm in ("cbls", LS_ARM)}
    if len(set(seeds.values())) > 1:
        problems.append(f"the arms ran different seeds: {seeds}")
    if _config_value(rows, "cpsat", "workers") != "0":
        problems.append("--results-dir's cpsat rows are not CP-SAT at its defaults (workers=0)")
    workers = _config_value(rows, LS_ARM, "workers")
    if workers in (None, "0"):
        problems.append("--cpsat-ls-results-dir's rows are not the fj + ls mode (workers >= 1)")
    threads = _config_value(rows, "cbls", "threads")
    if workers not in (None, "0") and workers != threads:
        problems.append(
            f"cbls ran {threads} threads and the fj + ls arm {workers} workers; #321's "
            "symmetric rule wants N workers beside N threads"
        )
    if len(set(_arm_builds(rows, "cpsat")) | set(_arm_builds(rows, LS_ARM))) > 1:
        problems.append(
            f"the CP-SAT arms ran different builds: defaults {_arm_builds(rows, 'cpsat')}, "
            f"fj + ls {_arm_builds(rows, LS_ARM)}"
        )
    for arm in THREE_ARMS:
        missing = [r.instance for r in rows if r.engine == arm and r.status == "not_run"]
        if missing:
            problems.append(f"{arm}: {len(missing)} not run: {_names(missing)}")
        unchecked = [
            f"{r.instance} ({r.verification_reason})"
            for r in rows
            if r.engine == arm and r.withheld and r.verification != VERIFICATION_FAIL
        ]
        if unchecked:
            problems.append(f"{arm}: {len(unchecked)} with no usable verdict: {_names(unchecked)}")
    return problems


def _arm_cpu(rows: list[Scored], arm: str) -> str:
    """Threads or workers as the arm ran; CP-SAT at its defaults picks its own count."""
    configured = _config_value(rows, arm, "threads" if arm == "cbls" else "workers")
    if configured != "0":
        return str(configured)
    started = sorted({r.threads_used for r in rows if r.engine == arm and r.threads_used})
    return f"own choice ({', '.join(map(str, started)) or 'not recorded'})"


def render_three_arm(
    rows: list[Scored],
    budget: float,
    roster_path: Path,
    instances: int,
    held_out: HeldOut | None,
) -> str:
    """The table #321 asks for: per-arm aggregates, then solved-by-only per pair."""
    builds = "; ".join(
        f"{THREE_ARM_LABELS[arm]} {', '.join(_arm_builds(rows, arm)) or 'not recorded'}"
        for arm in ("cbls", "cpsat")
    )
    lines = [
        "# MIPfeas: cbls, CP-SAT fj+ls, CP-SAT defaults",
        "",
        f"Roster {_roster_label(roster_path, rows, instances, held_out, quote='`')}, "
        f"budget {budget:g} s, seed {_config_value(rows, 'cbls', 'seed')} (CP-SAT at defaults "
        f"keeps its own). Builds: {builds}. "
        "The CP-SAT at defaults arm is the headline (#255); fj+ls shows how much of the gap "
        "is its local search (#321).",
        "",
    ]
    if instances != FULL_ROSTER_SIZE and not _is_held_out_table(rows, instances, held_out):
        lines += ["**WIRING CHECK: a partial roster, so not a published result.**", ""]
    per_arm = []
    for arm in THREE_ARMS:
        s = summarize(rows, arm)
        per_arm.append(
            [
                THREE_ARM_LABELS[arm],
                _arm_cpu(rows, arm),
                f"{s.feasible}/{s.scored}",
                str(s.matched_reference),
                str(s.invalid_model),
                str(s.errored),
                str(s.verification_failed),
                _num(s.shifted_geomean),
                _num(s.arithmetic_mean),
                _num(s.median),
            ]
        )
    lines += _md_table(
        [
            "Arm",
            "Threads/workers",
            "Feasible",
            "Matched reference",
            "Invalid model",
            "Errored",
            "Rejected",
            "PI SGM",
            "PI mean",
            "PI median",
        ],
        per_arm,
    )
    lines += [
        "",
        "Primal Integral: lower is better, 0 is optimal at once, 2 is never feasible. "
        "Invalid-model and errored rows (killed, or the instance unread) count in Feasible's "
        "denominator and score 2, as no solution. A row the independent check rejected "
        "publishes nothing and is left out of that arm's aggregates. Per-instance rows, "
        "defects and the machine record: the two-arm reports beside this table.",
        "",
        "## Solved by only one arm, per pair",
        "",
        "A pair compares only instances both arms searched: invalid-model, errored and "
        "rejected rows are out of Compared, so a solve the other arm could not attempt "
        "is not counted as solved by only one arm.",
        "",
    ]
    per_pair = []
    for first, second in itertools.combinations(THREE_ARMS, 2):
        parity = compare_feasibility(rows, (first, second))
        per_pair.append(
            [
                f"{THREE_ARM_LABELS[first]} / {THREE_ARM_LABELS[second]}",
                str(len(parity.considered)),
                str(len(parity.both_feasible)),
                str(len(parity.neither_feasible)),
                str(len(parity.only[first])),
                str(len(parity.only[second])),
            ]
        )
    lines += _md_table(
        ["Pair (A / B)", "Compared", "Both", "Neither", "A only", "B only"],
        per_pair,
    )
    return "\n".join(lines) + "\n"


def three_arm_rows_or_refuse(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    rows: list[Scored],
    roster: list[tuple[str, float, str]],
) -> list[Scored] | None:
    """The three arms' rows when asked for, before anything is written; None if not."""
    if not args.cpsat_ls_results_dir:
        return None
    if args.allow_unverified:
        parser.error("three-arm table refused: --allow-unverified would publish unchecked rows")
    three_arm_rows = rows + score_ls_arm(
        roster,
        Path(args.cpsat_ls_results_dir),
        args.budget,
        require_verification=not args.allow_unverified,
    )
    # Tolerances are checked across every row; the per-engine checks repeat harmlessly.
    check_uniform_configuration(three_arm_rows)
    problems = three_arm_problems(three_arm_rows)
    if problems:
        parser.error("three-arm table refused: " + "; ".join(problems))
    return three_arm_rows


def write_three_arm(
    rows: list[Scored] | None,
    budget: float,
    roster_path: Path,
    instances: int,
    held_out: HeldOut | None,
    out_path: Path,
    ls_dir: Path | None,
) -> bool:
    """Write the table and the fj + ls arm's own two-arm files; whether a defect fails it.

    The arm's rows go through the ordinary table and report against cbls, so it
    gets the per-instance record, the defect gates and the machine record the
    other two arms already have, and nothing is reimplemented for it.
    """
    if rows is None or ls_dir is None:
        return False
    pair = [r for r in rows if r.engine == "cbls"] + [
        r._replace(engine="cpsat") for r in rows if r.engine == LS_ARM
    ]
    summaries = [summarize(pair, engine) for engine in ENGINES]
    pair_out = out_path.with_name(f"{out_path.stem}_fj_ls.csv")
    write_comparison(pair_out, pair, summaries, budget, roster_path, held_out)
    run_record, run_count = read_run_record(ls_dir)
    pair_report = pair_out.with_name(f"{pair_out.stem}_report.md")
    atomic_write(
        pair_report,
        render_report(
            pair,
            summaries,
            budget,
            roster_path,
            pair_out,
            run_record=run_record,
            run_count=run_count,
            held_out=held_out,
        ),
    )
    path = out_path.with_name(f"{out_path.stem}_three_arm.md")
    atomic_write(path, render_three_arm(rows, budget, roster_path, instances, held_out))
    print(f"Three-arm table -> {path}\nfj + ls report -> {pair_report}")
    rejected = summaries[1].verification_failed
    defects = collect_defects(pair, summaries)
    if rejected or defects.total:
        print(
            f"\nDEFECT: {LS_ARM}: {rejected} solution(s) rejected by the independent check, "
            f"{defects.total} defect(s) in all against cbls; see {pair_report}.",
            file=sys.stderr,
        )
    return bool(rejected or defects.shape_flagged or summaries[1].below_reference)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, help="dir holding cbls/ and cpsat/")
    parser.add_argument("--roster", default="benchmarks/instances/mipfeas/roster.csv")
    parser.add_argument("--budget", type=float, required=True, help="seconds the runs were given")
    parser.add_argument("--out", required=True, help="comparison.csv to write")
    parser.add_argument(
        "--report",
        default=None,
        help="parity report to write (default: <out stem>_report.md beside the table). "
        "Leads with the defect counters and the feasibility difference sets, which is "
        "what the re-scoped correctness sweep is for; the anytime aggregate is kept "
        "beside them, not replaced by them",
    )
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="publish a feasible row that carries no verdict from verify_solution.py. "
        "For an older results directory only: a run made since #138 verifies as it "
        "goes, and a row nobody checked is what that issue exists to stop publishing. "
        "Never relaxes a verdict that says `fail`",
    )
    parser.add_argument(
        "--held-out",
        default=None,
        help="file naming, one per line, MIPfeas instances settings were tuned on. They "
        "are left out of --roster, which must then be the full 233-instance roster; the "
        "table scores the rest and is labelled a held-out roster instead of a wiring check",
    )
    parser.add_argument(
        "--cpsat-ls-results-dir",
        default=None,
        help="a results dir holding the CP-SAT fj + ls arm (cpsat/) beside --results-dir's "
        "cbls and CP-SAT at defaults: also writes <out stem>_three_arm.md (#321). Refused "
        "on an incomplete roster, an unchecked row, or arms that are not what they say",
    )
    args = parser.parse_args()

    roster_path = Path(args.roster)
    roster = read_roster(roster_path)
    results_dir = Path(args.results_dir)
    held_out = read_held_out(Path(args.held_out)) if args.held_out else None
    if held_out is not None:
        problems = held_out_problems([name for name, _, _ in roster], held_out)
        if problems:
            parser.error("; ".join(problems))
        left_out = set(held_out.names)
        roster = [entry for entry in roster if entry[0] not in left_out]

    rows = [
        score_instance(
            name,
            engine,
            value,
            kind,
            results_dir,
            args.budget,
            require_verification=not args.allow_unverified,
        )
        for name, value, kind in roster
        for engine in ENGINES
    ]
    summaries = [summarize(rows, engine) for engine in ENGINES]
    check_uniform_configuration(rows)
    arm_problem = non_default_arm_problem(rows, len(roster))
    if arm_problem:
        parser.error(arm_problem)

    three_arm_rows = three_arm_rows_or_refuse(args, parser, rows, roster)

    out_path = Path(args.out)
    write_comparison(out_path, rows, summaries, args.budget, roster_path, held_out)
    report_path = (
        Path(args.report) if args.report else out_path.with_name(f"{out_path.stem}_report.md")
    )
    run_record, run_count = read_run_record(results_dir)
    # Temp-then-rename, like the table above: the report is a published artifact
    # written AFTER the table, so a kill between the two would otherwise leave a
    # fresh table beside a torn or empty report.
    atomic_write(
        report_path,
        render_report(
            rows,
            summaries,
            args.budget,
            roster_path,
            out_path,
            run_record=run_record,
            run_count=run_count,
            held_out=held_out,
        ),
    )

    parity = compare_feasibility(rows)
    defects = collect_defects(rows, summaries)
    print(
        f"Scored {len(roster)} instances x {len(ENGINES)} engines at {args.budget}s -> {out_path}"
    )
    print(f"Parity report -> {report_path}")
    print(
        f"  defects={defects.total}  comparable={len(parity.considered)}/{parity.roster_size}  "
        f"agreement={parity.agreement}/{len(parity.considered)}  "
        + "  ".join(f"{e}_only={len(parity.only[e])}" for e in ENGINES)
    )
    for s in summaries:
        print(
            f"  {s.engine:<6} sgm={s.shifted_geomean:.4f} mean={s.arithmetic_mean:.4f} "
            f"median={s.median:.4f} feasible={s.feasible}/{s.scored} "
            f"matched_reference={s.matched_reference} "
            f"verification_failed={s.verification_failed} unverified={s.unverified} "
            f"not_run={s.not_run}"
        )
    rejected = [s for s in summaries if s.verification_failed]
    if rejected:
        # Louder than the incomplete-run warning below, because this is the one
        # thing the benchmark exists to detect: a solution the engine reported
        # feasible that is not feasible for the program in the file.
        print(
            "\nDEFECT: "
            + ", ".join(
                f"{s.engine}: {s.verification_failed} solution(s) rejected by the independent check"
                for s in rejected
            )
            + ". Their objectives are withheld; see the verification_reason column "
            "and the .verify.json files.",
            file=sys.stderr,
        )
    unverified = [s for s in summaries if s.unverified]
    if unverified:
        consequence = (
            "Those rows publish no objective; re-run them so they are checked."
            if not args.allow_unverified
            else "They were PUBLISHED UNCHECKED because --allow-unverified was given."
        )
        print(
            "\nWARNING: "
            + ", ".join(
                f"{s.engine}: {s.unverified} feasible row(s) with no verdict" for s in unverified
            )
            + ". "
            + consequence,
            file=sys.stderr,
        )
    if defects.shape_flagged:
        # Same standing as a rejected solution, and for the same reason: "both
        # engines solved the same program" is this benchmark's entire admission
        # ground, so a run that demonstrably breaks it must not score at exit 0
        # for an unattended wrapper that only checks `$?`.
        print(
            f"\nDEFECT: {defects.shape_flagged} model-shape disagreement(s) the stated rule "
            "does not account for. The two engines did not read the same program; see section 4 "
            "of the report and the shape_agreement column.",
            file=sys.stderr,
        )
    if run_record is None:
        print(
            f"\nWARNING: no {RUN_RECORD_FILENAME} beside {results_dir}, so this table "
            "records no host, no core count and no concurrency. A wall-clock-limited "
            "comparison without those is not reproducible; see section 8 of the report.",
            file=sys.stderr,
        )
    incomplete = [s for s in summaries if s.not_run]
    if incomplete:
        print(
            "\nWARNING: the roster is not fully covered "
            f"({', '.join(f'{s.engine}: {s.not_run} not run' for s in incomplete)}). "
            "Aggregates cover only the instances that ran and are not comparable to a "
            "published MIPfeas score.",
            file=sys.stderr,
        )
    ls_defect = write_three_arm(
        three_arm_rows,
        args.budget,
        roster_path,
        len(roster),
        held_out,
        out_path,
        Path(args.cpsat_ls_results_dir) if args.cpsat_ls_results_dir else None,
    )
    # Non-zero when a solution was rejected, or when the two engines demonstrably
    # read different programs: a correctness benchmark whose checker refused a
    # published point -- or whose admission ground is broken -- must not score at
    # exit 0.
    return 1 if rejected or ls_defect or defects.shape_flagged else 0


if __name__ == "__main__":
    sys.exit(main())
