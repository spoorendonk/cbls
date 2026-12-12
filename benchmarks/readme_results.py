"""Render the README's and `docs/results.md`'s results tables from the committed rows.

The README's `## Results` table (one line per benchmark, UC-CHPED with its UC hook) and
its legend sit between `<!-- results:begin -->` and `<!-- results:end -->`;
`docs/results.md` has the metrics (`metrics`) and one block per benchmark (`mipfeas`,
`minlplib`, `uc-chped`: cbls without and with its hook, `pwl` and `exact` at one
reference), and `docs/uc-chped.md` two per-row tables
(`uc-chped-rows`, `uc-chped-hook-rows`) and cbls without against with the hook
(`uc-chped-hook-effect`), each between
`<!-- NAME:begin -->` and `<!-- NAME:end -->`. The blocks are generator-owned:
every number in them is derived here from the rows committed beside each
benchmark, through that benchmark's own scorer:

* MIPfeas: `instances/mipfeas/comparison.csv`, `primal_integral.py`'s scored
  table (cbls against CP-SAT at its defaults), one row per engine on each
  instance of `roster.csv` less `tuned.txt`;
* MINLPLib: `instances/minlplib/nontrivial/` (`bounds.csv` the roster, the cbls
  rows `comparison.csv`, the SCIP rows `scip.csv`, and the run's cbls staging
  and SCIP shard stamps), scored by `gm_ratio.score` as `gm_ratio.run` does;
* UC-CHPED: `instances/uc-chped/equal-time/primal_integral.csv`, one row per
  (row, method, seed) as `score.py` computes it, on `score.py`'s roster; and
  `equal-time-hook/` the same with cbls's UC hook against the same SCIP runs,
  its reference refused unless at most `equal-time/`'s on every row, and its
  `without_hook.csv` `equal-time/`'s cbls runs at that reference.

Each set's `readme_run.json` names its run date, engine commit, hardware (the
CPU, its cores and threads, as its `hardware_source` gives them) and the sha256 of
every file read here, plus what the rows omit (MINLPLib's SCIP run date and
threads, UC-CHPED's full SCIP version), format-checked fields whose only source
is the record; a record that no
longer matches, or does not list, a file is refused, as is a roster the rows do
not cover exactly. Tables name the run date, not the commit.

The MINLPLib ratio's 95% CI is a t-interval on the pool's paired log ratios
log(cbls gap+1) - log(SCIP gap+1), whose mean is the log of the ratio.

Usage, from any directory:

    .venv/bin/python benchmarks/readme_results.py [--write | --check]
        README.md docs/results.md docs/uc-chped.md

A file with any `docs/results.md` marker holds that page's four blocks, one
with any application-page marker that page's three blocks (a file with both
is refused), any other file the README's one. With neither flag every block is printed. `--check`
exits 1 naming each stale block; any refusal exits 2. `--write` writes a
temporary file and renames it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import statistics
import sys
import textwrap
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common.primal_integral import (  # noqa: E402
    GEOMETRIC_MEAN_SHIFT,
    NO_SOLUTION_GAP,
    ZERO_TOLERANCE,
    shifted_geometric_mean,
)
from benchmarks.common.records import atomic_write  # noqa: E402
from benchmarks.minlplib.campaign_report import load_scip  # noqa: E402
from benchmarks.minlplib.gm_ratio import (  # noqa: E402
    WIN_FACTOR,
    CblsSide,
    ScipSide,
    Score,
    cbls_solved,
    gap_plus_one,
    load_cbls_table,
    load_roster,
    names_list,
    reconcile_budget,
    reconcile_shard_seed,
    scip_budget,
    scip_solved,
    score,
    staging_budget,
)
from benchmarks.minlplib.run_benchmark import STAMP_NAME, roster_fingerprint  # noqa: E402
from benchmarks.minlplib.runner import CLAIM_EXCLUDED  # noqa: E402
from benchmarks.mipfeas.primal_integral import (  # noqa: E402
    COMPARISON_COLUMNS,
    ENGINES,
    SEARCHED_STATUSES,
    Verification,
    held_out_problems,
    read_held_out,
    read_roster,
    withholds,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from benchmarks.minlplib.reference_solve import Bound

BENCHMARKS = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS.parent
MIPFEAS_DIR = BENCHMARKS / "instances" / "mipfeas"
MINLPLIB_DIR = BENCHMARKS / "instances" / "minlplib" / "nontrivial"
UC_CHPED_DIR = BENCHMARKS / "instances" / "uc-chped" / "equal-time"
#: The same rows with cbls's UC inner-solver hook, against the same SCIP runs (#473).
UC_HOOK_DIR = BENCHMARKS / "instances" / "uc-chped" / "equal-time-hook"
RUN_RECORD = "readme_run.json"
README = REPO_ROOT / "README.md"
RESULTS_PAGE = REPO_ROOT / "docs" / "results.md"
UC_PAGE = REPO_ROOT / "docs" / "uc-chped.md"
REPO_URL = "https://github.com/spoorendonk/cbls"


def markers(block: str) -> tuple[str, str]:
    """A block's begin and end comments."""
    return f"<!-- {block}:begin -->", f"<!-- {block}:end -->"


#: The README's one block, and `docs/results.md`'s, in page order.
BLOCK = "results"
BEGIN, END = markers(BLOCK)
PAGE_BLOCKS = ("metrics", "mipfeas", "minlplib", "uc-chped")
#: The application page's blocks: UC-CHPED row by row, without and with the hook, and
#: cbls without against with it.
UC_PAGE_BLOCKS = ("uc-chped-rows", "uc-chped-hook-rows", "uc-chped-hook-effect")

EXIT_STALE = 1
EXIT_REFUSED = 2

#: The UC-CHPED arms, cbls first, as `score.py` names them.
UC_METHODS = ("cbls", "pwl", "exact")
SCIP_METHODS = ("pwl", "exact")
#: The results page's UC table: cbls without the hook (`cbls`) and with it (`hook`).
UC_JOINT_METHODS = ("cbls", "hook", "pwl", "exact")

#: UC-CHPED's scorer, whose `ROSTER` the rows must cover; its directory is no package.
UC_SCORE = BENCHMARKS / "uc-chped" / "score.py"

#: A UC-CHPED row's `status` prefix when its (row, method) has no driver record.
STAND_IN = "STAND-IN:"

#: The MINLPLib run's stamps, beside its rows as each driver wrote them.
CBLS_STAMP = f"cbls/{STAMP_NAME}"
SCIP_STAMP = f"scip/{STAMP_NAME}"


class RefusedError(ValueError):
    """The committed rows cannot give the table; the message says why."""


# --------------------------------------------------------------------------
# Run records.
# --------------------------------------------------------------------------


#: A run record's `hardware`: the CPU, its physical cores and hardware threads, and
#: anything after (its memory), as the record's `hardware_source` gives them (#491).
HARDWARE = re.compile(
    r"(?P<cpu>[^,\s][^,\n]*), (?P<cores>[1-9]\d*) cores / (?P<threads>[1-9]\d*) threads"
    r"(, [^\n]+)?"
)


@dataclass(frozen=True)
class RunRecord:
    run_date: str
    engine_commit: str
    #: `HARDWARE`'s form.
    hardware: str
    #: The whole record, for a set's own fields (UC-CHPED's `cbls_seeds`).
    fields: dict[str, object] = field(default_factory=dict, compare=False)


def _record_hardware(record: dict[str, object], path: Path) -> str:
    """The record's `hardware`, refused unless in `HARDWARE`'s form and with a non-blank
    `hardware_source`, the record it says the values came from (#491)."""
    hardware = record.get("hardware")
    match = HARDWARE.fullmatch(hardware) if isinstance(hardware, str) else None
    if match is None or int(match["threads"]) < int(match["cores"]):
        raise RefusedError(
            f"{path}: hardware {hardware!r} is not 'CPU, N cores / M threads[, memory]'"
            " with threads >= cores"
        )
    source = record.get("hardware_source")
    if not isinstance(source, str) or not source.strip():
        raise RefusedError(f"{path}: hardware has no hardware_source naming its record")
    return match.string


def load_run_record(directory: Path, files: Sequence[str]) -> RunRecord:
    """`readme_run.json`, refused unless it lists every one of `files`, each with its sha256."""
    path = directory / RUN_RECORD
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise RefusedError(f"{path}: {err}") from err
    rows = record.get("rows") if isinstance(record, dict) else None
    if not isinstance(rows, dict) or not rows:
        raise RefusedError(f"{path}: no rows files named")
    unlisted = [name for name in files if name not in rows]
    if unlisted:
        verb = "is" if len(unlisted) == 1 else "are"
        raise RefusedError(f"{path}: {', '.join(unlisted)} {verb} not in the run record")
    for name, digest in rows.items():
        try:
            actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        except OSError as err:
            raise RefusedError(f"{path}: {name}: {err.strerror}") from err
        if actual != digest:
            raise RefusedError(f"{path}: {name} has sha256 {actual}, the record {digest}")
    run_date, commit = record.get("run_date"), record.get("engine_commit")
    if not isinstance(run_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", run_date):
        raise RefusedError(f"{path}: run_date {run_date!r} is not YYYY-MM-DD")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RefusedError(f"{path}: engine_commit {commit!r} is not a full sha")
    hardware = _record_hardware(record, path)
    return RunRecord(run_date=run_date, engine_commit=commit, hardware=hardware, fields=record)


def record_date(record: RunRecord, key: str, where: Path) -> str:
    """A `YYYY-MM-DD` field of the run record, refused otherwise."""
    value = record.fields.get(key)
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise RefusedError(f"{where}: {key} {value!r} is not YYYY-MM-DD")
    return value


def record_count(record: RunRecord, key: str, where: Path) -> int:
    """A positive integer field of the run record, refused otherwise."""
    value = record.fields.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise RefusedError(f"{where}: {key} {value!r} is not a positive integer")
    return value


def _same_commit(short: str, record: RunRecord, where: str) -> None:
    if not short or not record.engine_commit.startswith(short):
        raise RefusedError(f"{where}: rows at commit {short!r}, record {record.engine_commit}")


# --------------------------------------------------------------------------
# MIPfeas: comparison.csv, primal_integral.py's scored table.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Mipfeas:
    instances: int
    budget_seconds: float
    feasible: dict[str, int]
    #: Shifted geometric mean of the primal integral over the rows that published one.
    sgm: dict[str, float]
    cpsat_version: str
    #: The `threads=` of the cbls rows' `config` cell.
    cbls_threads: int
    #: CP-SAT's `threads_used`: the workers it started, on every row that records one.
    cpsat_workers: int
    record: RunRecord
    #: The rest of `primal_integral.summarize`'s columns, per engine, over the published rows.
    matched: dict[str, int] = field(default_factory=dict)
    mean: dict[str, float] = field(default_factory=dict)
    median: dict[str, float] = field(default_factory=dict)
    #: Published rows whose status is not one that searched (invalid model, killed).
    did_not_search: dict[str, int] = field(default_factory=dict)
    #: The roster instances left out as tuning ones, and the seed of the cbls config cells.
    tuned: int = 0
    cbls_seed: int = 0
    #: Published rows MIPfeas's own script would score 2 for stopping early (`_stopped_early`).
    stopped_early: dict[str, int] = field(default_factory=dict)


def _stopped_early(row: dict[str, str], budget: float) -> bool:
    """Whether `create_primalintegral.py`'s early-stop rule, which the scorer leaves out
    (#506), would score the row 2: over 1 s before the limit, above the reference."""
    return (
        row["solve_seconds"] != ""
        and float(row["solve_seconds"]) < budget - 1
        and 0 < float(row["final_gap"]) < NO_SOLUTION_GAP
    )


def _comparison_rows(path: Path) -> list[dict[str, str]]:
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    reader = csv.DictReader(lines)
    if tuple(reader.fieldnames or ()) != COMPARISON_COLUMNS:
        raise RefusedError(f"{path}: columns are not primal_integral.py's COMPARISON_COLUMNS")
    return list(reader)


def _header_budget(path: Path) -> float:
    match = re.search(r"^# Budget:\s+([0-9.]+)s per instance", path.read_text(), re.MULTILINE)
    if match is None:
        raise RefusedError(f"{path}: no '# Budget:' line")
    return float(match.group(1))


def _held_out_roster(directory: Path) -> list[str]:
    """`roster.csv` less `tuned.txt`, as `primal_integral.py --held-out` derives it."""
    try:
        full = [name for name, _, _ in read_roster(directory / "roster.csv")]
        held_out = read_held_out(directory / "tuned.txt")
    except ValueError as err:
        raise RefusedError(str(err)) from err
    problems = held_out_problems(full, held_out)
    if problems:
        raise RefusedError("; ".join(problems))
    return [name for name in full if name not in set(held_out.names)]


def _check_one_row_each(path: Path, rows: list[dict[str, str]], roster: list[str]) -> None:
    """Refuse rows that are not exactly one per (roster instance, engine)."""
    counts = Counter((r["instance"], r["engine"]) for r in rows)
    outside = sorted({i for i, _ in counts} - set(roster))
    if outside:
        raise RefusedError(f"{path}: instances outside the held-out roster: {names_list(outside)}")
    missing = [f"{i} ({e})" for i in roster for e in ENGINES if counts[(i, e)] == 0]
    if missing:
        raise RefusedError(f"{path}: {len(missing)} missing from the rows: {names_list(missing)}")
    repeated = [f"{i} ({e}): {n} rows, not one" for (i, e), n in counts.items() if n > 1]
    if repeated:
        raise RefusedError(f"{path}: {names_list(repeated)}")


def _withheld(row: dict[str, str]) -> bool:
    """`primal_integral.withholds` on the row's own cells, verification required as published."""
    verdict = Verification(
        verdict=row["verification"],
        reason=row["verification_reason"],
        marginal=row["verification_marginal"] == "1",
        tolerances="",
    )
    return withholds(row["status"], verdict, require_verification=True)


def mipfeas_summary(directory: Path = MIPFEAS_DIR) -> Mipfeas:
    """Feasible counts and the primal integral's shifted GM, as `primal_integral.summarize`.

    A row publishes a score when `primal_integral.withholds` keeps it (a failed,
    errored or missing verdict withholds a feasible row). A `not_run` row is
    refused: `primal_integral.py` banners such a table INCOMPLETE RUN.
    """
    record = load_run_record(directory, ["comparison.csv", "roster.csv", "tuned.txt"])
    path = directory / "comparison.csv"
    rows = _comparison_rows(path)
    engines = sorted({r["engine"] for r in rows})
    if engines != sorted(ENGINES):
        raise RefusedError(f"{path}: engines {engines}, expected {sorted(ENGINES)}")
    held_out = _held_out_roster(directory)
    _check_one_row_each(path, rows, held_out)
    not_run = Counter(r["engine"] for r in rows if r["status"] == "not_run")
    if not_run:
        short = "; ".join(f"{e}: {n} not run" for e, n in sorted(not_run.items()))
        raise RefusedError(f"{path}: INCOMPLETE RUN ({short})")
    workers = {_config_value(r["config"], "workers") for r in rows if r["engine"] == "cpsat"}
    if workers - {None} != {"0"}:
        shown = sorted(str(w) for w in workers)
        raise RefusedError(f"{path}: CP-SAT rows not at its defaults (workers {shown})")
    published = [r for r in rows if not _withheld(r)]
    feasible = {
        e: sum(r["engine"] == e and r["status"] == "feasible" for r in published) for e in engines
    }
    integrals = {
        e: [float(r["primal_integral"]) for r in published if r["engine"] == e] for e in engines
    }
    sgm = {e: shifted_geometric_mean(integrals[e]) for e in engines}
    # A killed job records no version: `unknown`, read as no evidence either way.
    commits = {r["provenance"] for r in rows if r["engine"] == "cbls"} - {"unknown"}
    versions = {r["provenance"] for r in rows if r["engine"] == "cpsat"} - {"unknown"}
    if len(commits) != 1 or len(versions) != 1:
        raise RefusedError(f"{path}: mixed provenance {sorted(commits)} / {sorted(versions)}")
    _same_commit(commits.pop(), record, str(path))
    # A killed row has an empty config cell: no evidence either way, as for `workers`.
    threads = {_config_value(r["config"], "threads") for r in rows if r["engine"] == "cbls"}
    threads -= {None}
    cbls_threads = threads.pop() if len(threads) == 1 else None
    if cbls_threads is None or not cbls_threads.isdigit():
        raise RefusedError(f"{path}: cbls config cells do not name one thread count")
    seeds = {_config_value(r["config"], "seed") for r in rows if r["engine"] == "cbls"} - {None}
    cbls_seed = seeds.pop() if len(seeds) == 1 else None
    if cbls_seed is None or not cbls_seed.isdigit():
        raise RefusedError(f"{path}: cbls config cells do not name one seed")
    # A row that never started CP-SAT (invalid model, killed) records none.
    workers_used = {r["threads_used"] for r in rows if r["engine"] == "cpsat"} - {""}
    cpsat_workers = workers_used.pop() if len(workers_used) == 1 else ""
    if not cpsat_workers.isdigit():
        raise RefusedError(f"{path}: CP-SAT rows do not record one worker count")
    budget = _header_budget(path)
    return Mipfeas(
        instances=len({r["instance"] for r in rows}),
        budget_seconds=budget,
        feasible=feasible,
        sgm=sgm,
        cpsat_version=versions.pop(),
        cbls_threads=int(cbls_threads),
        cpsat_workers=int(cpsat_workers),
        record=record,
        matched={
            e: sum(r["engine"] == e and float(r["final_gap"]) < ZERO_TOLERANCE for r in published)
            for e in engines
        },
        mean={e: statistics.fmean(v) if v else math.nan for e, v in integrals.items()},
        median={e: statistics.median(v) if v else math.nan for e, v in integrals.items()},
        did_not_search={
            e: sum(r["engine"] == e and r["status"] not in SEARCHED_STATUSES for r in published)
            for e in engines
        },
        tuned=len(read_roster(directory / "roster.csv")) - len(held_out),
        cbls_seed=int(cbls_seed),
        stopped_early={
            e: sum(r["engine"] == e and _stopped_early(r, budget) for r in published)
            for e in engines
        },
    )


def _config_value(config: str, key: str) -> str | None:
    """`key`'s value in a `k=v;k=v` config cell, or None when the cell has none."""
    for part in config.split(";"):
        name, sep, value = part.partition("=")
        if sep and name == key:
            return value
    return None


# --------------------------------------------------------------------------
# MINLPLib: the nontrivial roster, scored by gm_ratio.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ScipRun:
    """How SCIP's MINLPLib rows were run: not in the rows or stamp, so the run record's fields."""

    run_date: str
    threads: int
    concurrent_solves: int


@dataclass(frozen=True)
class Minlplib:
    score: Score
    scip: ScipRun
    record: RunRecord
    #: Per pool instance, log(cbls gap+1) - log(SCIP gap+1): their mean is log(ratio).
    log_ratios: tuple[float, ...] = ()
    #: The cbls stamp's seed.
    cbls_seed: int = 0

    def ratio_ci(self) -> tuple[float, float] | None:
        """The ratio's 95% CI, a t-interval on `log_ratios`; None below two pairs."""
        return t_interval(self.log_ratios)


def _t_cdf(t: float, df: int) -> float:
    """Student's t CDF at `t >= 0`: 1 - I_x(df/2, 1/2) / 2 with x = df / (df + t^2)."""
    a, b, x = df / 2.0, 0.5, df / (df + t * t)
    return 1.0 - 0.5 * _regularized_beta(a, b, x)


def _regularized_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b) by its continued fraction (modified Lentz), on the side where it converges."""
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_beta(b, a, 1.0 - x)
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(log_front + a * math.log(x) + b * math.log1p(-x)) / a
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    f = d
    for m in range(1, 1000):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            f *= c * d
        if abs(c * d - 1.0) < 1e-15:
            break
    return front * f


def t_quantile(p: float, df: int) -> float:
    """Student's t quantile for `0.5 <= p < 1`, by bisection on `_t_cdf`: exact to a float."""
    low, high = 0.0, 1.0
    while _t_cdf(high, df) < p:
        high *= 2.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if _t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def t_interval(logs: Sequence[float], level: float = 0.95) -> tuple[float, float] | None:
    """exp of the t-interval on the mean of `logs`; None below two values."""
    n = len(logs)
    if n < 2:
        return None
    half = t_quantile((1.0 + level) / 2.0, n - 1) * statistics.stdev(logs) / math.sqrt(n)
    mean = statistics.fmean(logs)
    return math.exp(mean - half), math.exp(mean + half)


def pool_log_ratios(bounds: Sequence[Bound], cbls: CblsSide, scip: ScipSide) -> tuple[float, ...]:
    """`score`'s GM pool, paired: both solved, a finite best known, not claim-excluded."""
    return tuple(
        math.log(gap_plus_one(cbls.rows[b.instance].gap_pct))
        - math.log(gap_plus_one(scip.rows[b.instance].gap_pct))
        for b in bounds
        if b.instance not in CLAIM_EXCLUDED
        and b.instance in cbls.present()
        and b.instance in scip.present()
        and cbls_solved(b.instance, cbls)
        and scip_solved(b.instance, scip)
        and math.isfinite(b.primal_bks)
    )


def _stamp(path: Path) -> dict[str, str]:
    """A driver stamp's `key=value` lines."""
    pairs = (line.partition("=") for line in path.read_text().splitlines())
    return {key.strip(): value.strip() for key, sep, value in pairs if sep}


def minlplib_summary(directory: Path = MINLPLIB_DIR) -> Minlplib:
    """`gm_ratio.score` over the assembled cbls and SCIP rows, as `gm_ratio.run` scores a run.

    `bounds.csv` is the roster; the cbls stamp names it by fingerprint, and
    `score` refuses an instance missing from either side. The budget is
    reconciled across SCIP's rows and both stamps, and refused when none records one.
    """
    files = ["bounds.csv", "comparison.csv", "scip.csv", CBLS_STAMP, SCIP_STAMP]
    record = load_run_record(directory, files)
    stamp = _stamp(directory / CBLS_STAMP)
    if stamp.get("roster") != roster_fingerprint(directory):
        raise RefusedError(
            f"{directory / CBLS_STAMP}: roster {stamp.get('roster')!r}, but bounds.csv is "
            f"{roster_fingerprint(directory)}"
        )
    _same_commit(stamp.get("commit", ""), record, str(directory / CBLS_STAMP))
    bounds = load_roster(directory / "bounds.csv")
    roster = {b.instance: b for b in bounds}
    cbls = CblsSide(rows=load_cbls_table(directory / "comparison.csv", roster))
    scip_rows = load_scip(directory / "scip.csv")
    unknown = sorted(set(scip_rows) - set(roster))
    if unknown:
        raise RefusedError(f"{directory / 'scip.csv'}: instances outside bounds.csv: {unknown}")
    scip = ScipSide(rows=scip_rows, failures={})
    budget = reconcile_budget(
        {
            "SCIP scip_version": scip_budget(scip),
            "SCIP shard stamp": staging_budget(directory / "scip"),
            "cbls staging stamp": staging_budget(directory / "cbls"),
        },
        None,
    )
    if budget.seconds is None:
        raise RefusedError(f"{directory}: no budget in SCIP's rows or either stamp")
    reconcile_shard_seed(scip, directory / "scip")
    result = score(bounds, cbls, scip, budget=budget)
    _same_commit(result.provenance.commit_sha, record, str(directory / "comparison.csv"))
    logs = pool_log_ratios(bounds, cbls, scip)
    if len(logs) != result.gm_pool or (
        logs and not math.isclose(math.exp(statistics.fmean(logs)), result.ratio, rel_tol=1e-9)
    ):
        raise RefusedError(f"{directory}: the paired pool is not gm_ratio.score's")
    seed = stamp.get("seed", "")
    if not seed.isdigit():
        raise RefusedError(f"{directory / CBLS_STAMP}: seed {seed!r} is not a number")
    where = directory / RUN_RECORD
    scip_run = ScipRun(
        run_date=record_date(record, "scip_run_date", where),
        threads=record_count(record, "scip_threads", where),
        concurrent_solves=record_count(record, "scip_concurrent_solves", where),
    )
    return Minlplib(
        score=result, scip=scip_run, record=record, log_ratios=logs, cbls_seed=int(seed)
    )


# --------------------------------------------------------------------------
# UC-CHPED: the equal-time primal integrals.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class UcRow:
    instance: str
    periods: int
    budget_seconds: float
    #: The objective every gap on the row is measured against (`score.py`'s reference).
    reference: float
    #: cbls: the median over its seeds; pwl and exact: their one run.
    primal_integral: dict[str, float]
    #: The same, of the final primal gap in percent; None with no incumbent.
    final_gap: dict[str, float | None]
    #: cbls's best seed's final gap: 0 there when that seed set the row's reference.
    lowest_cbls_gap: float | None
    seeds: int


@dataclass(frozen=True)
class UcChped:
    rows: list[UcRow]
    scip_version: str
    #: The `threads` column: cbls's from its search_config, SCIP's from its driver records.
    cbls_threads: int
    scip_threads: int
    record: RunRecord
    #: The arms the counts compare; the results page's joint table adds "hook".
    methods: tuple[str, ...] = UC_METHODS

    def lowest_integral(self, method: str) -> int:
        """Rows where `method`'s primal integral is strictly below every other's."""
        return sum(
            all(
                r.primal_integral[method] < r.primal_integral[m]
                for m in self.methods
                if m != method
            )
            for r in self.rows
        )

    def best_final_gap(self, method: str) -> int:
        """Rows where `method` ends with the best final gap or ties it, at `score.py`'s
        printed 0.01 % resolution; an arm with no incumbent is never best."""

        return sum(
            r.final_gap[method] is not None
            and all(_shown(r.final_gap[method]) <= _shown(r.final_gap[m]) for m in self.methods)
            for r in self.rows
        )

    def alone_final_gap(self, method: str) -> int:
        """Rows where `method`'s final gap, as printed, is strictly below every other's."""
        return sum(
            r.final_gap[method] is not None
            and all(
                _shown(r.final_gap[method]) < _shown(r.final_gap[m])
                for m in self.methods
                if m != method
            )
            for r in self.rows
        )

    def self_referenced(self) -> list[UcRow]:
        """Rows whose reference is a cbls run's own final result: its best seed's gap 0, no
        SCIP arm's (`score.py` takes the lowest objective any run or the source reached)."""
        return [
            r
            for r in self.rows
            if r.lowest_cbls_gap == 0.0 and all(r.final_gap[m] != 0.0 for m in SCIP_METHODS)
        ]


def _shown(gap: float | None) -> float:
    """A final gap at `score.py`'s printed 0.01 %; no incumbent is never best."""
    return float("inf") if gap is None else round(gap, 2)


def uc_roster() -> dict[str, tuple[int, ...]]:
    """`score.py`'s published `ROSTER`, loaded by path; registered first, as dataclasses need."""
    name = "benchmarks_uc_chped_score"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, UC_SCORE)
        if spec is None or spec.loader is None:  # pragma: no cover - a broken checkout
            raise RefusedError(f"{UC_SCORE}: cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            # A half-run module left registered would be served to the next call.
            sys.modules.pop(name, None)
            raise
    roster: dict[str, tuple[int, ...]] = module.ROSTER
    return roster


def _cbls_seeds(record: RunRecord, where: Path) -> dict[int, list[str]]:
    """The run record's `cbls_seeds`: horizon -> the seeds cbls ran each row of it at."""
    raw = record.fields.get("cbls_seeds")
    if not isinstance(raw, dict) or not raw:
        raise RefusedError(f"{where}: no cbls_seeds by horizon")
    seeds: dict[int, list[str]] = {}
    for periods, values in raw.items():
        if not (
            isinstance(periods, str)
            and periods.isdigit()
            and isinstance(values, list)
            and values
            and all(isinstance(v, int) and not isinstance(v, bool) for v in values)
        ):
            raise RefusedError(f"{where}: cbls_seeds {periods!r}: {values!r} is not T: [seeds]")
        seeds[int(periods)] = sorted(str(v) for v in values)
    return seeds


def _check_uc_roster(path: Path, pairs: set[tuple[str, int]]) -> None:
    """Refuse rows that do not cover `score.py`'s roster exactly."""
    wanted = [(name, t) for name, horizons in uc_roster().items() for t in horizons]
    outside = sorted(f"{i} T={t}" for i, t in pairs - set(wanted))
    if outside:
        raise RefusedError(f"{path}: rows outside score.py's roster: {names_list(outside)}")
    missing = [f"{i} T={t}" for i, t in wanted if (i, t) not in pairs]
    if missing:
        raise RefusedError(f"{path}: {len(missing)} missing from the rows: {names_list(missing)}")


def _uc_row(
    where: str,
    instance: str,
    periods: int,
    cells: list[dict[str, str]],
    expected_seeds: dict[int, list[str]],
) -> UcRow:
    """One (row, T): cbls at the recorded seeds, each SCIP method once, one budget."""
    by_method = {m: [c for c in cells if c["method"] == m] for m in UC_METHODS}
    if any(not v for v in by_method.values()) or any(
        len(by_method[m]) != 1 for m in ("pwl", "exact")
    ):
        raise RefusedError(f"{where} lacks one run per SCIP method")
    seeds = sorted(c["seed"] for c in by_method["cbls"])
    if seeds != expected_seeds.get(periods):
        raise RefusedError(
            f"{where} has cbls seeds {seeds}, the run record {expected_seeds.get(periods)}"
        )
    if len(cells) != sum(len(v) for v in by_method.values()):
        raise RefusedError(f"{where} names an unknown method")
    budgets = {float(c["budget_s"]) for c in cells}
    if len(budgets) != 1:
        raise RefusedError(f"{where} at budgets {sorted(budgets)}")
    references = {float(c["reference"]) for c in cells}
    if len(references) != 1:
        raise RefusedError(f"{where} against references {sorted(references)}")

    def gaps(group: list[dict[str, str]]) -> list[float]:
        return [float(c["final_gap_pct"]) for c in group if c["final_gap_pct"]]

    def median_gap(group: list[dict[str, str]]) -> float | None:
        found = gaps(group)
        return statistics.median(found) if found else None

    return UcRow(
        instance=instance,
        periods=periods,
        budget_seconds=float(budgets.pop()),
        reference=references.pop(),
        primal_integral={
            m: statistics.median(float(c["primal_integral"]) for c in by_method[m])
            for m in UC_METHODS
        },
        final_gap={m: median_gap(by_method[m]) for m in UC_METHODS},
        lowest_cbls_gap=min(gaps(by_method["cbls"]), default=None),
        seeds=len(by_method["cbls"]),
    )


def uc_chped_summary(directory: Path = UC_CHPED_DIR) -> UcChped:
    """Per row, cbls's median primal integral and final gap over its seeds, and SCIP's arms'.

    The rows cover `score.py`'s roster exactly, cbls at the run record's seeds on
    each row and each SCIP method once.
    """
    record = load_run_record(directory, ["primal_integral.csv"])
    path = directory / "primal_integral.csv"
    expected_seeds = _cbls_seeds(record, directory / RUN_RECORD)
    with path.open(newline="") as fh:
        raw = list(csv.DictReader(fh))
    grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
    for r in raw:
        grouped.setdefault((r["instance"], int(r["periods"])), []).append(r)
    _check_uc_roster(path, set(grouped))
    rows = [
        _uc_row(f"{path}: {instance} T={periods}", instance, periods, cells, expected_seeds)
        for (instance, periods), cells in grouped.items()
    ]
    solvers = {r["solver"] for r in raw}
    cbls = sorted(s for s in solvers if s.startswith("cbls "))
    scip = sorted(s for s in solvers if s.startswith("SCIP "))
    if len(cbls) != 1 or len(scip) != 1 or len(solvers) != 2:
        raise RefusedError(f"{path}: mixed solvers {sorted(solvers)}")
    _same_commit(cbls[0].removeprefix("cbls "), record, str(path))

    def one_thread_count(scip_arm: bool) -> int:
        """The arm's one count over its recorded rows; a stand-in (no driver record) has none."""
        counts = {
            r.get("threads") or ""
            for r in raw
            if (r["method"] != "cbls") == scip_arm and not r["status"].startswith(STAND_IN)
        }
        if len(counts) != 1 or not next(iter(counts)).isdigit():
            raise RefusedError(f"{path}: threads {sorted(counts)} where one count was expected")
        return int(counts.pop())

    # The rows carry SCIP's numeric version; the record adds what it omits ("preview").
    rows_version = scip[0].removeprefix("SCIP ")
    scip_version = record.fields.get("scip_version")
    if not isinstance(scip_version, str) or scip_version.split(" ")[0] != rows_version:
        raise RefusedError(
            f"{directory / RUN_RECORD}: scip_version {scip_version!r}, the rows SCIP {rows_version}"
        )
    return UcChped(
        rows=rows,
        scip_version=scip_version,
        cbls_threads=one_thread_count(scip_arm=False),
        scip_threads=one_thread_count(scip_arm=True),
        record=record,
    )


# --------------------------------------------------------------------------
# The block.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Results:
    mipfeas: Mipfeas
    minlplib: Minlplib
    uc_chped: UcChped
    #: The same rows with the UC hook: the application page's second table.
    uc_hook: UcChped
    #: cbls without and with the hook against one reference: the application page's.
    uc_hook_effect: UcHookEffect
    #: Both cbls runs, `pwl` and `exact` against that reference: the results page's table.
    uc_joint: UcChped


def check_hook_reference(generic: UcChped, hook: UcChped) -> None:
    """Refuse unless the hook rows cover the generic ones and each row's reference is at most
    the generic run's: the pages say the hook table's reference is the lowest objective of both
    cbls runs, SCIP's and the source, and the hook campaign's own reference (score.py's over
    the hook runs, SCIP's and the source) is that only when it is."""
    by_row = {(r.instance, r.periods): r for r in hook.rows}
    if set(by_row) != {(r.instance, r.periods) for r in generic.rows}:
        raise RefusedError(f"{UC_HOOK_DIR}: rows differ from {UC_CHPED_DIR}'s")
    above = [
        f"{r.instance} T={r.periods}"
        for r in generic.rows
        if by_row[(r.instance, r.periods)].reference > r.reference
    ]
    if above:
        raise RefusedError(
            f"{UC_HOOK_DIR}: reference above {UC_CHPED_DIR}'s on {names_list(above)}; "
            "score both campaigns against the lower one"
        )


#: The generic cbls runs scored against the hook rows' reference, beside the hook rows.
UC_WITHOUT_HOOK = "without_hook.csv"


@dataclass(frozen=True)
class UcHookEffect:
    """Per row, cbls's median primal integral and final gap without and with the hook,
    both against the hook rows' reference."""

    #: (row, without, with): each a (median PI, median final gap %) pair.
    rows: list[tuple[UcRow, tuple[float, float], tuple[float, float]]]
    #: Per row, the lowest final gap of any without-hook seed: 0 where it set the reference.
    without_lowest_gap: dict[tuple[str, int], float]


def _without_hook_row(
    where: str, cells: list[dict[str, str]], row: UcRow, same: UcRow, seeds: list[str] | None
) -> tuple[tuple[float, float], float]:
    """One row's (median PI, median final gap %) from `without_hook.csv` and its lowest seed
    gap, refused unless it is the generic table's runs (`same`) at the hook row's reference."""
    if sorted(c["seed"] for c in cells) != seeds:
        raise RefusedError(f"{where}: seeds other than the generic run record's")
    if {float(c["reference"]) for c in cells} != {row.reference}:
        raise RefusedError(f"{where}: reference other than the hook row's {row.reference!r}")
    if {float(c["budget_s"]) for c in cells} != {row.budget_seconds}:
        raise RefusedError(f"{where}: budget other than the hook row's")
    gaps = [float(c["final_gap_pct"]) for c in cells if c["final_gap_pct"]]
    if not gaps:
        raise RefusedError(f"{where}: no cbls run with an incumbent")
    without = (
        statistics.median(float(c["primal_integral"]) for c in cells),
        statistics.median(gaps),
    )
    # The same runs as the generic table: equal medians at its reference, and at a lower one
    # no smaller (a lower reference only raises every gap, so every integral too).
    pi, gap = same.primal_integral["cbls"], same.final_gap["cbls"]
    if same.reference == row.reference and without != (pi, gap):
        raise RefusedError(f"{where}: at the generic reference, not the generic table's runs")
    if gap is None or without[0] < pi or without[1] < gap:
        raise RefusedError(f"{where}: below the generic table's, not the generic table's runs")
    return without, min(gaps)


def uc_hook_effect(generic: UcChped, hook: UcChped) -> UcHookEffect:
    """`without_hook.csv`: the generic run's cbls rows (its commit, its seeds) re-scored
    against each hook row's reference, refused otherwise (`_without_hook_row`); a row's gap
    is the median over the seeds that found a solution, as `_uc_row`'s."""
    path = UC_HOOK_DIR / UC_WITHOUT_HOOK
    load_run_record(UC_HOOK_DIR, [UC_WITHOUT_HOOK])
    with path.open(newline="") as fh:
        raw = list(csv.DictReader(fh))
    if {r["method"] for r in raw} != {"cbls"} or len({r["solver"] for r in raw}) != 1:
        raise RefusedError(f"{path}: not one cbls run's rows")
    _same_commit(raw[0]["solver"].removeprefix("cbls "), generic.record, str(path))
    seeds = _cbls_seeds(generic.record, UC_CHPED_DIR / RUN_RECORD)
    grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
    for r in raw:
        grouped.setdefault((r["instance"], int(r["periods"])), []).append(r)
    by_row = {(r.instance, r.periods): r for r in hook.rows}
    generic_rows = {(r.instance, r.periods): r for r in generic.rows}
    if set(grouped) != set(by_row):
        raise RefusedError(f"{path}: rows differ from {UC_HOOK_DIR / 'primal_integral.csv'}'s")
    rows = []
    lowest: dict[tuple[str, int], float] = {}
    for pair, cells in grouped.items():
        row = by_row[pair]
        with_gap = row.final_gap["cbls"]
        if with_gap is None:
            raise RefusedError(
                f"{UC_HOOK_DIR / 'primal_integral.csv'}: {pair}: no hook run with an incumbent"
            )
        where = f"{path}: {pair[0]} T={pair[1]}"
        without, lowest[pair] = _without_hook_row(
            where, cells, row, generic_rows[pair], seeds.get(pair[1])
        )
        rows.append((row, without, (row.primal_integral["cbls"], with_gap)))
    return UcHookEffect(rows=sorted(rows, key=lambda r: _uc_order(r[0])), without_lowest_gap=lowest)


def uc_joint(hook: UcChped, effect: UcHookEffect) -> UcChped:
    """The hook rows with cbls without the hook beside them (`cbls`; the hook's arm as `hook`),
    every arm against the hook rows' reference: the results page's one UC table."""
    rows = []
    for row, without, _ in effect.rows:
        pair = (row.instance, row.periods)
        cbls_gaps = [
            g for g in (row.lowest_cbls_gap, effect.without_lowest_gap[pair]) if g is not None
        ]
        rows.append(
            replace(
                row,
                primal_integral={
                    **row.primal_integral,
                    "hook": row.primal_integral["cbls"],
                    "cbls": without[0],
                },
                final_gap={**row.final_gap, "hook": row.final_gap["cbls"], "cbls": without[1]},
                lowest_cbls_gap=min(cbls_gaps) if cbls_gaps else None,
            )
        )
    return replace(hook, rows=rows, methods=UC_JOINT_METHODS)


def load_results() -> Results:
    generic, hook = uc_chped_summary(), uc_chped_summary(UC_HOOK_DIR)
    check_hook_reference(generic, hook)
    effect = uc_hook_effect(generic, hook)
    return Results(
        mipfeas_summary(), minlplib_summary(), generic, hook, effect, uc_joint(hook, effect)
    )


#: How the block names each UC-CHPED arm.
UC_NAMES = {
    "cbls": "cbls",
    "hook": "cbls with the UC hook",
    "pwl": "Pedroso's method",
    "exact": "SCIP's MINLP",
}


#: Decimals the block prints MIPfeas's shifted GM and MINLPLib's GM(gap+1) and ratio at.
SGM_DIGITS = 3
GM_DIGITS = 2


def standing(cbls: float, other: float, digits: int) -> str:
    """cbls against a comparator on a lower-is-better summary; NaN compares with nothing.

    Compared as printed at `digits` decimals, so the words never contradict the numbers.
    """
    if math.isnan(cbls) or math.isnan(other):
        return "not comparable with"
    shown_cbls, shown_other = (float(f"{v:.{digits}f}") for v in (cbls, other))
    if shown_cbls == shown_other:
        return "level with"
    return "ahead of" if shown_cbls < shown_other else "behind"


def reading(cbls: float, other: float, comparator: str, digits: int) -> str:
    """The Reading cell, worded from `standing` so it cannot disagree with the numbers."""
    words = standing(cbls, other, digits)
    if words == "ahead of":
        return "cbls ahead"
    if words == "behind":
        return f"{comparator} ahead"
    return f"cbls {words} {comparator}"


def _leaders(count: Callable[[str], int], methods: Sequence[str]) -> list[str]:
    """Every arm with the most rows by `count`: more than one is a tie, not a lead."""
    best = max(count(m) for m in methods)
    return [m for m in methods if count(m) == best]


def _arm_names(methods: list[str], arm_names: Mapping[str, str]) -> str:
    names = [arm_names[m] for m in methods]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


#: The README's reading names the run without the hook apart: its "cbls" column is the hook's.
UC_README_NAMES = {**UC_NAMES, "cbls": "cbls without the hook"}


def uc_reading(uc: UcChped, arm_names: Mapping[str, str] = UC_NAMES) -> str:
    """Who leads most rows on the primal integral, and who on the final gap; a tie is level."""
    first = _leaders(uc.lowest_integral, uc.methods)
    ends = _leaders(uc.best_final_gap, uc.methods)
    if first == ends:
        if len(first) == 1:
            return f"{_arm_names(first, arm_names)} first to good solutions and ends better"
        return f"{_arm_names(first, arm_names)} level on the primal integral and the final gap"
    head = (
        f"{_arm_names(first, arm_names)} first to good solutions"
        if len(first) == 1
        else f"{_arm_names(first, arm_names)} level on the primal integral"
    )
    tail = (
        f"{_arm_names(ends, arm_names)} ends better"
        if len(ends) == 1
        else f"{_arm_names(ends, arm_names)} level on the final gap"
    )
    return f"{head}, {tail}"


def _threads(n: int) -> str:
    return "single-threaded" if n == 1 else f"on {n} threads"


def _on(hardware: str) -> str:
    """A record's `HARDWARE` as `on CPU (N cores, M threads)`; the memory is left to the record."""
    match = HARDWARE.fullmatch(hardware)
    if match is None:
        raise RefusedError(f"hardware {hardware!r} is not 'CPU, N cores / M threads[, memory]'")
    return f"on {match['cpu']} ({match['cores']} cores, {match['threads']} threads)"


def render_metrics() -> str:
    """The results page's metric definitions, one bullet each."""
    return "\n".join(_bullet(m) for m in _metrics())


def _metrics() -> list[str]:
    """Each metric defined once, GM(gap+1) as `gm_ratio`'s MEASURE_RULE scores it."""
    win_pct = round((WIN_FACTOR - 1) * 100, 6)
    return [
        "Primal integral: the gap to the best known, averaged over the time limit; 0 (best known "
        "from the start) to 2 (never feasible); MIPfeas: geometric mean shifted "
        f"{GEOMETRIC_MEAN_SHIFT:g}.",
        "GM(gap+1): geometric mean of 1 + % gap (negative as 0) over instances both solve with a "
        "finite best known; ratio below 1: cbls ahead; a win: the other's gap+1 over "
        f"{win_pct:g} % larger, else a tie.",
    ]


#: Bullets wrap here, so the block's source lines stay short.
BULLET_WIDTH = 100


def _bullet(text: str) -> str:
    return textwrap.fill(
        text,
        width=BULLET_WIDTH,
        initial_indent="- ",
        subsequent_indent="  ",
        break_long_words=False,
        break_on_hyphens=False,
    )


def _uc_counts(uc: UcChped, method: str) -> str:
    of = f"of {len(uc.rows)}"
    return (
        f"lowest PI on {uc.lowest_integral(method)} {of}, "
        f"best or tied final gap on {uc.best_final_gap(method)} {of}"
    )


def render(r: Results) -> str:
    """The block's body: one line per benchmark, cbls against its best comparator, and a legend;
    the setup and the full tables are on the results page. UC-CHPED is cbls with its UC hook,
    the application's default (#504), counted as the results page's table counts it (#503)."""
    mf, ml, uc = r.mipfeas, r.minlplib.score, r.uc_joint
    if ml.provenance.budget.seconds is None:
        raise RefusedError("MINLPLib: no budget recorded")
    budgets = sorted({row.budget_seconds for row in uc.rows})
    span = f"{budgets[0]:g}" if budgets[0] == budgets[-1] else f"{budgets[0]:g}-{budgets[-1]:g}"
    # The SCIP arm ahead on the final gap, then on the primal integral.
    rival = max(SCIP_METHODS, key=lambda m: (uc.best_final_gap(m), uc.lowest_integral(m)))
    table = [
        "| Benchmark | cbls | Best comparator | Reading |",
        "|---|---|---|---|",
        f"| MIPfeas: {mf.instances} MIPLIB instances, {mf.budget_seconds:g} s "
        f"| {mf.feasible['cbls']} feasible, PI {mf.sgm['cbls']:.{SGM_DIGITS}f} "
        f"| CP-SAT: {mf.feasible['cpsat']} feasible, PI {mf.sgm['cpsat']:.{SGM_DIGITS}f} "
        f"| {reading(mf.sgm['cbls'], mf.sgm['cpsat'], 'CP-SAT', SGM_DIGITS)} |",
        f"| MINLPLib: {ml.n_scored} nontrivial instances, {ml.provenance.budget.seconds:g} s "
        f"| {ml.cbls_feasible} feasible, GM(gap+1) {ml.gm_cbls:.{GM_DIGITS}f} "
        f"| SCIP: {ml.scip_feasible} feasible, GM(gap+1) {ml.gm_scip:.{GM_DIGITS}f} "
        f"| {reading(ml.ratio, 1.0, 'SCIP', GM_DIGITS)} |",
        f"| UC-CHPED: {len(uc.rows)} unit-commitment rows, {span} s "
        f"| with its UC hook (tuned on these rows): {_uc_counts(uc, 'hook')} "
        f"| {UC_NAMES[rival]}: {_uc_counts(uc, rival)} | {uc_reading(uc, UC_README_NAMES)} |",
    ]
    legend = (
        "PI: primal integral (MIPfeas: its shifted geometric mean); GM(gap+1): geometric mean "
        "of 1 + % gap over the instances both solve with a finite best known; lower is better "
        "for both."
    )
    return "\n".join([*table, "", _paragraph(legend)])


# --------------------------------------------------------------------------
# docs/results.md: one block per benchmark, its setup and its table.
# --------------------------------------------------------------------------

#: The page's paragraphs wrap here.
PAGE_WIDTH = 80

#: Decimals the page prints MINLPLib's ratio and its CI at.
RATIO_DIGITS = 3


@dataclass(frozen=True)
class Column:
    header: str
    values: list[float]
    digits: int
    lower_better: bool


def _bolded(c: Column) -> list[str]:
    """The column's cells, the best as printed in bold where at least two differ."""
    cells = [f"{v:.{c.digits}f}" for v in c.values]
    shown = [float(cell) for cell in cells]
    if len(set(shown)) < 2 or any(math.isnan(v) for v in shown):
        return cells
    best = min(shown) if c.lower_better else max(shown)
    return [f"**{cell}**" if v == best else cell for cell, v in zip(cells, shown, strict=True)]


def _table(first: str, names: list[str], columns: list[Column]) -> list[str]:
    cells = [_bolded(c) for c in columns]
    return [
        "| " + " | ".join([first, *(c.header for c in columns)]) + " |",
        "|" + "---|" * (len(columns) + 1),
        *(
            "| " + " | ".join([name, *(column[i] for column in cells)]) + " |"
            for i, name in enumerate(names)
        ),
    ]


def _paragraph(text: str) -> str:
    return textwrap.fill(text, width=PAGE_WIDTH, break_long_words=False, break_on_hyphens=False)


def _rows_link(directory: Path, name: str = "") -> str:
    """A link to a committed rows file, or to the directory with no `name`."""
    rel = directory.relative_to(REPO_ROOT).as_posix()
    if name:
        return f"[`{rel}/{name}`]({REPO_URL}/blob/main/{rel}/{name})"
    return f"[`{rel}/`]({REPO_URL}/tree/main/{rel})"


def _and(items: Sequence[object]) -> str:
    words = [str(i) for i in items]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def render_mipfeas(mf: Mipfeas, directory: Path = MIPFEAS_DIR) -> str:
    """Setup and `primal_integral.summarize`'s columns, cbls against CP-SAT."""
    engines = ("cbls", "cpsat")
    setup = (
        f"Run {mf.record.run_date} {_on(mf.record.hardware)}: {mf.instances} held-out MIPLIB "
        f"instances (`roster.csv` less {mf.tuned} tuning ones), {mf.budget_seconds:g} s each; "
        f"cbls seed {mf.cbls_seed} {_threads(mf.cbls_threads)}; CP-SAT (OR-Tools "
        f"{mf.cpsat_version}) at its defaults, {mf.cpsat_workers} workers, on its presolved "
        "model. The penalty is the one in MIPfeas's own scoring script. Its rule that scores "
        "2 for a run stopping over 1 s early above the reference is not applied; it would "
        f"hit {mf.stopped_early['cpsat']} CP-SAT runs and {mf.stopped_early['cbls']} cbls runs. "
        f"Rows: {_rows_link(directory, 'comparison.csv')}."
    )

    def column(header: str, values: Mapping[str, float], digits: int, lower: bool) -> Column:
        return Column(header, [float(values[e]) for e in engines], digits, lower)

    columns = [
        column("Feasible", mf.feasible, 0, lower=False),
        column("Matched the MIPLIB reference", mf.matched, 0, lower=False),
        column("Primal integral, SGM", mf.sgm, SGM_DIGITS, lower=True),
        column("mean", mf.mean, SGM_DIGITS, lower=True),
        column("median", mf.median, SGM_DIGITS, lower=True),
        column("Did not search", mf.did_not_search, 0, lower=True),
    ]
    return "\n".join([_paragraph(setup), "", *_table("Solver", ["cbls", "CP-SAT"], columns)])


def render_minlplib(ml: Minlplib, directory: Path = MINLPLIB_DIR) -> str:
    """Setup, each side's counts and GM(gap+1), and the paired ratio with its CI."""
    s = ml.score
    threads = s.provenance.cbls_threads
    if threads is None or s.provenance.budget.seconds is None:
        raise RefusedError("MINLPLib: the cbls rows record no threads or no budget")
    version = s.provenance.scip_version.split(" / ")[0].removeprefix("SCIP ")
    setup = (
        f"Mittelmann's nontrivial roster, {s.n_counted} instances counted, "
        f"{s.provenance.budget.seconds:g} s each. cbls seed {ml.cbls_seed} {_threads(threads)} "
        f"at its defaults, run {ml.record.run_date} {_on(ml.record.hardware)}; SCIP {version} "
        f"at its defaults, {_threads(ml.scip.threads)}, {ml.scip.concurrent_solves} solves at "
        f"once, run {ml.scip.run_date}. The pool is the {s.gm_pool} instances both solve with a "
        f"finite best known. Rows: {_rows_link(directory)}."
    )
    columns = [
        Column("Feasible", [s.cbls_feasible, s.scip_feasible], 0, lower_better=False),
        Column("Feasible, only this solver", [s.only_cbls, s.only_scip], 0, lower_better=False),
        Column("GM(gap+1) on the pool", [s.gm_cbls, s.gm_scip], GM_DIGITS, lower_better=True),
        Column("Wins on the pool", [s.wins, s.losses], 0, lower_better=False),
    ]
    ci = ml.ratio_ci()
    interval = (
        ""
        if ci is None or math.isnan(s.ratio)
        else f", 95% CI {ci[0]:.{RATIO_DIGITS}f}-{ci[1]:.{RATIO_DIGITS}f} (a t-interval on "
        f"the {len(ml.log_ratios)} paired log ratios)"
    )
    ratio = f"Ratio cbls/SCIP {s.ratio:.{RATIO_DIGITS}f}{interval}; {s.ties} ties."
    return "\n".join(
        [_paragraph(setup), "", *_table("Solver", ["cbls", "SCIP"], columns), "", _bullet(ratio)]
    )


@dataclass(frozen=True)
class UcArm:
    """How a UC page names the cbls arm of one set of rows."""

    #: In the counts table and the seeds sentence.
    name: str
    #: The per-row table's column label.
    column: str
    #: Whose result a self-referenced row's reference is.
    owner: str
    directory: Path


UC_GENERIC = UcArm("cbls", "cbls", "cbls's", UC_CHPED_DIR)
UC_HOOK = UcArm("cbls with the UC hook", "hook", "the hook build's", UC_HOOK_DIR)
#: The results page's seeds sentence, for both cbls runs (refused unless their seeds agree).
UC_EACH = UcArm("Each cbls run", "cbls", "one of the cbls runs'", UC_HOOK_DIR)


def _uc_seeds(uc: UcChped, arm: UcArm) -> str:
    """cbls's seeds per horizon, the set on most rows first: 'the median of seeds 1, 2 and 42'."""
    seeds = _cbls_seeds(uc.record, arm.directory / RUN_RECORD)
    rows = Counter(r.periods for r in uc.rows)
    groups: dict[tuple[int, ...], list[int]] = {}
    for periods, values in sorted(seeds.items()):
        groups.setdefault(tuple(sorted(int(v) for v in values)), []).append(periods)
    ranked = sorted(groups.items(), key=lambda g: -sum(rows[t] for t in g[1]))

    def words(values: tuple[int, ...]) -> str:
        return (
            f"seed {values[0]} alone" if len(values) == 1 else f"the median of seeds {_and(values)}"
        )

    head = f"{arm.name} is {words(ranked[0][0])}"
    rest = [
        f"{words(values)} on the {sum(rows[t] for t in horizons)} rows of {_and(horizons)} periods"
        for values, horizons in ranked[1:]
    ]
    return ", ".join([head, *rest])


def _uc_row_name(r: UcRow) -> str:
    return (
        f"`{r.instance}`"
        if r.instance.endswith(f"-{r.periods}p")
        else f"`{r.instance}` T={r.periods}"
    )


def render_uc_chped(r: Results) -> str:
    """The results page's UC-CHPED block: cbls without and with the UC hook, `pwl` and `exact`,
    all against the hook rows' reference (`check_hook_reference`), counted as `UcChped`."""
    generic, hook, uc = r.uc_chped, r.uc_hook, r.uc_joint
    if generic.record.hardware != hook.record.hardware:
        raise RefusedError(f"{UC_HOOK_DIR}: hardware other than {UC_CHPED_DIR}'s")
    seeds = _cbls_seeds(generic.record, UC_CHPED_DIR / RUN_RECORD)
    if _cbls_seeds(hook.record, UC_HOOK_DIR / RUN_RECORD) != seeds:
        raise RefusedError(f"{UC_HOOK_DIR}: cbls seeds other than {UC_CHPED_DIR}'s")
    if (generic.cbls_threads, generic.scip_threads) != (hook.cbls_threads, hook.scip_threads):
        raise RefusedError(f"{UC_HOOK_DIR}: threads other than {UC_CHPED_DIR}'s")
    budgets = sorted({row.budget_seconds for row in uc.rows})
    span = f"{budgets[0]:g}" if budgets[0] == budgets[-1] else f"{budgets[0]:g}-{budgets[-1]:g}"
    threads = (
        f"{uc.cbls_threads} threads for every method"
        if uc.cbls_threads == uc.scip_threads
        else f"cbls {_threads(uc.cbls_threads)}, SCIP {_threads(uc.scip_threads)}"
    )
    setup = (
        f"Run {generic.record.run_date} (cbls) and {hook.record.run_date} (with the UC hook) "
        f"{_on(hook.record.hardware)}: the {len(uc.rows)} rows of "
        "[the application page](uc-chped.md), demand as the source's equality, "
        f"an equal wall budget per horizon ({span} s), {threads}. "
        f"{_uc_seeds(hook, UC_EACH)}; Pedroso et al.'s method (`pwl`) and SCIP's MINLP "
        f"(`exact`) run once each on SCIP {uc.scip_version}. Each gap is to the lowest objective "
        "any method or the source reached; final gaps within 0.01 % tie. Rows: "
        f"{_rows_link(UC_HOOK_DIR, 'primal_integral.csv')} and "
        f"{_rows_link(UC_HOOK_DIR, UC_WITHOUT_HOOK)} (cbls without the hook)."
    )
    of = f"(of {len(uc.rows)})"

    def column(header: str, count: Callable[[str], int]) -> Column:
        return Column(header, [count(m) for m in uc.methods], 0, lower_better=False)

    columns = [
        column(f"Lowest primal integral {of}", uc.lowest_integral),
        column(f"Best or tied final gap {of}", uc.best_final_gap),
        column(f"Best final gap alone {of}", uc.alone_final_gap),
    ]
    names = [f"{UC_NAMES[m]} (`{m}`)" if m in SCIP_METHODS else UC_NAMES[m] for m in uc.methods]
    lines = [_paragraph(setup), "", *_table("Method", names, columns), ""]
    own = uc.self_referenced()
    if own:
        lines.append(
            _bullet(
                f"On {_and([_uc_row_name(row) for row in own])} the reference is "
                f"{UC_EACH.owner} own best final result, so that run's best gap there is 0 "
                "by construction."
            )
        )
    lines.append(
        _bullet("Not held out: the hook's flags were tuned on these same rows and budgets.")
    )
    return "\n".join(lines)


#: Decimals of the per-row table: primal integrals and final gaps (score.py's 0.01 %).
UC_INTEGRAL_DIGITS = 4
UC_GAP_DIGITS = 2


def _uc_integral_cells(values: Sequence[float]) -> list[str]:
    """One row's primal integrals, the strictly lowest raw one in bold, as
    `UcChped.lowest_integral` counts it; none on a raw tie."""
    best = [i for i, v in enumerate(values) if all(v < o for j, o in enumerate(values) if j != i)]
    cells = [f"{v:.{UC_INTEGRAL_DIGITS}f}" for v in values]
    return [f"**{c}**" if i in best else c for i, c in enumerate(cells)]


def _uc_gap_cells(values: Sequence[float | None]) -> list[str]:
    """One row's final gaps, every one tied for lowest at the printed 0.01 % in bold, as
    `UcChped.best_final_gap` counts it; `-` (never bold) for a method with no incumbent."""
    present = [_shown(v) for v in values if v is not None]
    best = min(present) if present else None
    return [
        "-"
        if v is None
        else (f"**{v:.{UC_GAP_DIGITS}f}**" if _shown(v) == best else f"{v:.{UC_GAP_DIGITS}f}")
        for v in values
    ]


def _uc_order(r: UcRow) -> tuple[int, int]:
    """Smallest system first, then the horizon: `ucp13` T=1 before `ucp200-168p`."""
    units = re.match(r"ucp(\d+)", r.instance)
    if units is None:
        raise RefusedError(f"UC row {r.instance!r}: not a ucp<units> instance")
    return (int(units[1]), r.periods)


def render_uc_rows(uc: UcChped, arm: UcArm = UC_GENERIC) -> str:
    """The application page's table: per row, each method's primal integral and final gap."""
    labels = [arm.column if m == "cbls" else m for m in UC_METHODS]
    heads = [f"PI {m}" for m in labels] + [f"Gap % {m}" for m in labels]
    lines = [
        "| " + " | ".join(["Row", "Budget (s)", *heads]) + " |",
        "|---|" + "---:|" * (len(heads) + 1),
    ]
    for r in sorted(uc.rows, key=_uc_order):
        integrals = _uc_integral_cells([r.primal_integral[m] for m in UC_METHODS])
        gaps = _uc_gap_cells([r.final_gap[m] for m in UC_METHODS])
        cells = [_uc_row_name(r), f"{r.budget_seconds:g}", *integrals, *gaps]
        lines.append("| " + " | ".join(cells) + " |")
    own = uc.self_referenced()
    if own:
        rows = _and([_uc_row_name(r) for r in own])
        lines += [
            "",
            _paragraph(
                f"On {rows} the reference is {arm.owner} own best final result, "
                "so its best seed's gap there is 0 by construction."
            ),
        ]
    return "\n".join(lines)


def render_uc_hook_effect(effect: UcHookEffect) -> str:
    """The application page's with-and-without table: rows where each cbls run has the lower
    median primal integral and final gap, both as the per-row tables print them (4 and 2
    decimals; a tie there counts for neither), each one's median over the rows, pwl's and
    exact's median primal integral at the same reference (their gaps lack an incumbent on
    some rows; `-` where a cell does not apply), and the rows files.

    Unlike `lowest_integral` and the per-row tables' bold (raw values, one arm against two
    SCIP methods), this counts at the printed digits: two cbls runs a reader compares side by
    side, as #473's read-out did (#502)."""
    n = len(effect.rows)

    def integral(v: float) -> float:
        return round(v, UC_INTEGRAL_DIGITS)

    def lower(i: int, index: int, shown: Callable[[float], float]) -> int:
        """Rows where side `i` (0 without, 1 with) is strictly below the other."""
        return sum(shown(sides[i][index]) < shown(sides[1 - i][index]) for _, *sides in effect.rows)

    def median(i: int, index: int) -> float:
        return statistics.median(sides[i][index] for _, *sides in effect.rows)

    def scip(method: str) -> str:
        pi = statistics.median(row.primal_integral[method] for row, *_ in effect.rows)
        return f"{pi:.{UC_INTEGRAL_DIGITS}f}"

    gap = _shown
    lines = [
        f"| Against the hook table's reference ({n} rows) | cbls without the hook"
        " | cbls with it | pwl | exact |",
        "|---|---:|---:|---:|---:|",
        "| Lower primal integral, cbls runs only (ties at 4 decimals to neither) |"
        f" {lower(0, 0, integral)} | {lower(1, 0, integral)} | - | - |",
        "| Lower final gap, cbls runs only (ties at 0.01 % to neither) |"
        f" {lower(0, 1, gap)} | {lower(1, 1, gap)} | - | - |",
        f"| Median primal integral over the rows | {median(0, 0):.{UC_INTEGRAL_DIGITS}f}"
        f" | {median(1, 0):.{UC_INTEGRAL_DIGITS}f} | {scip('pwl')} | {scip('exact')} |",
        f"| Median final gap % over the rows | {median(0, 1):.{UC_GAP_DIGITS}f}"
        f" | {median(1, 1):.{UC_GAP_DIGITS}f} | - | - |",
        "",
        _paragraph(
            f"Rows: {_rows_link(UC_HOOK_DIR, UC_WITHOUT_HOOK)} (cbls without the hook) and"
            f" {_rows_link(UC_HOOK_DIR, 'primal_integral.csv')}."
        ),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The files: the README's block and the pages'.
# --------------------------------------------------------------------------


def render_blocks(r: Results) -> dict[str, str]:
    """Every block's body, by name."""
    return {
        BLOCK: render(r),
        "metrics": render_metrics(),
        "mipfeas": render_mipfeas(r.mipfeas),
        "minlplib": render_minlplib(r.minlplib),
        "uc-chped": render_uc_chped(r),
        "uc-chped-rows": render_uc_rows(r.uc_chped),
        "uc-chped-hook-rows": render_uc_rows(r.uc_hook, UC_HOOK),
        "uc-chped-hook-effect": render_uc_hook_effect(r.uc_hook_effect),
    }


def blocks_in(text: str) -> tuple[str, ...]:
    """A page's blocks when the text has any of their markers, else the README's."""
    found = [
        g for g in (PAGE_BLOCKS, UC_PAGE_BLOCKS) if any(m in text for b in g for m in markers(b))
    ]
    if len(found) > 1:
        raise RefusedError("a file holds both the results page's and the UC page's blocks")
    return found[0] if found else (BLOCK,)


def _span(text: str, name: str, where: Path) -> tuple[int, int]:
    """Where block `name` sits in `text`, markers included; refused unless exactly once."""
    begin, end = markers(name)
    match = re.search(re.escape(begin) + r"\n.*?" + re.escape(end), text, re.DOTALL)
    if text.count(begin) != 1 or text.count(end) != 1 or match is None:
        raise RefusedError(f"{where}: needs exactly one {begin} ... {end} block")
    return match.start(), match.end()


def _marked(name: str, body: str) -> str:
    begin, end = markers(name)
    return f"{begin}\n{body}\n{end}"


def apply_blocks(text: str, bodies: dict[str, str], where: Path) -> str:
    """`text` with each of its blocks' bodies replaced."""
    for name in blocks_in(text):
        start, stop = _span(text, name, where)
        text = text[:start] + _marked(name, bodies[name]) + text[stop:]
    return text


def stale_blocks(text: str, bodies: dict[str, str], where: Path) -> list[str]:
    """The names of the file's blocks that differ from the rendering."""
    stale = []
    for name in blocks_in(text):
        start, stop = _span(text, name, where)
        if text[start:stop] != _marked(name, bodies[name]):
            stale.append(name)
    return stale


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--write", type=Path, nargs="+", metavar="FILE", help="rewrite each file's blocks"
    )
    action.add_argument(
        "--check", type=Path, nargs="+", metavar="FILE", help="exit 1 if any block is stale"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        bodies = render_blocks(load_results())
        if args.check:
            stale = [
                (path, name)
                for path in args.check
                for name in stale_blocks(path.read_text(), bodies, path)
            ]
            for path, name in stale:
                print(
                    f"{path}: block {name!r} is stale; regenerate it with "
                    f"benchmarks/readme_results.py --write {path}",
                    file=sys.stderr,
                )
            return EXIT_STALE if stale else 0
        if args.write:
            # Every file is rendered before any is written, so a refusal from the rows or a
            # block writes nothing; each file is then replaced atomically on its own.
            texts = {path: path.read_text() for path in args.write}
            new = {path: apply_blocks(text, bodies, path) for path, text in texts.items()}
            for path, text in new.items():
                atomic_write(path, text)
                print(f"rewrote {', '.join(blocks_in(texts[path]))} in {path}")
            return 0
    # The scorers' loaders refuse a malformed cell or a missing column with ValueError
    # (gm_ratio's RefusedError among them) or KeyError: every refusal exits EXIT_REFUSED.
    except (ValueError, KeyError, OSError) as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    print("\n\n".join(_marked(name, body) for name, body in bodies.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
