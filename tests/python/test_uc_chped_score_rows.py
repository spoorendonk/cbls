"""`score.py --rows`, `--rows-append` and `--reference-from`: the per-run rows (#505).

The committed `equal-time*/` rows files are these options' output; the campaign here is
`test_uc_chped_score`'s synthetic one, with driver records, and its numbers hand-computed.
"""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import pytest
from test_uc_chped_score import (
    EQ_CONFIG,
    REPO,
    ROSTER,
    complete,
    driver_record,
    measured,
    run_score,
    seed_rows,
    trace_args,
    two_seeds_eq,
    write_jsonl,
    write_table,
    write_trace,
)

if TYPE_CHECKING:
    from pathlib import Path

ROWS_HEADER = (
    "instance,periods,budget_s,reference,method,seed,primal_integral,final_gap_pct,"
    "solver,status,threads"
)

Row = tuple[str, str, str, str, str, str, float, float | None, str, str, str]

#: The campaign's rows, in order, at its own references: 100.5 (exact's UB), 200 (every
#: run's) and 5000 (seed 1's). PI is over [0, 3] s; a gap is |z - ref| / max(|z|, |ref|).
EXPECTED: list[Row] = [
    # Seed 1: 2 on [0, 1.5), 24.5/125 on [1.5, 3); seed 2: 3.5/104 throughout.
    ("ucp13", "1", "3", "100.5", "cbls", "1", (3 + 0.294) / 3, 150 / 102, "cbls abc1234", "", "4"),
    ("ucp13", "1", "3", "100.5", "cbls", "2", 3.5 / 104, 350 / 104, "cbls abc1234", "", "4"),
    # pwl: 2.5/103 on [0, 2), 0.5/101 on [2, 3); exact: 2 on [0, 1), 0.5/101 on [1, 3).
    (
        "ucp13",
        "1",
        "3",
        "100.5",
        "pwl",
        "",
        (5 / 103 + 0.5 / 101) / 3,
        50 / 101,
        "SCIP 10.0.0",
        "converged",
        "4",
    ),
    (
        "ucp13",
        "1",
        "3",
        "100.5",
        "exact",
        "",
        (2 + 1 / 101) / 3,
        0.0,
        "SCIP 10.0.0",
        "optimal",
        "4",
    ),
    ("ucp13", "3", "3", "200.0", "cbls", "1", 0.0, 0.0, "cbls abc1234", "", "4"),
    ("ucp13", "3", "3", "200.0", "cbls", "2", 0.0, 0.0, "cbls abc1234", "", "4"),
    ("ucp13", "3", "3", "200.0", "pwl", "", 2.0, None, "SCIP 10.0.0", "converged", "4"),
    ("ucp13", "3", "3", "200.0", "exact", "", 2.0, None, "SCIP 10.0.0", "optimal", "4"),
    # Seed 1: 2 on [0, 2) then 0; seed 2: 2 then 1/2.
    ("ucp100-48p", "48", "3", "5000.0", "cbls", "1", 4 / 3, 0.0, "cbls abc1234", "", "4"),
    ("ucp100-48p", "48", "3", "5000.0", "cbls", "2", 1.5, 50.0, "cbls abc1234", "", "4"),
    ("ucp100-48p", "48", "3", "5000.0", "pwl", "", 2.0, None, "SCIP 10.0.0", "converged", "4"),
    # A stand-in record has no measured threads.
    ("ucp100-48p", "48", "3", "5000.0", "exact", "", 2.0, None, "SCIP 10.0.0", "STAND-IN: x", ""),
]


def campaign(tmp_path: Path, *, reverse: bool = False) -> list[str]:
    """The tables, roster, driver records and traces of one equal-time campaign."""
    scip = write_jsonl(
        tmp_path / "scip.jsonl",
        complete(
            [
                driver_record(
                    "ucp13", 1, "pwl", 100.0, 101.0, trajectory=[[0.0, 103.0], [2.0, 101.0]]
                ),
                driver_record("ucp13", 1, "exact", 99.0, 100.5, trajectory=[[1.0, 101.0]]),
                driver_record("ucp100", 48, "exact", None, None, status="STAND-IN: x"),
            ]
        ),
    )
    tables = [str(t) for t in two_seeds_eq(tmp_path)]
    return [
        *(tables[::-1] if reverse else tables),
        *ROSTER,
        "--scip",
        str(scip),
        *trace_args(tmp_path),
    ]


def scored(*argv: object) -> str:
    result = run_score(*argv)
    assert result.returncode == 0, result.stderr
    return result.stdout


def refused(*argv: object) -> str:
    result = run_score(*argv)
    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    return result.stderr


def read_rows(path: Path) -> list[list[str]]:
    with path.open(newline="") as fh:
        return list(csv.reader(fh))


def assert_rows(path: Path, expected: list[Row]) -> None:
    header, *rows = read_rows(path)
    assert ",".join(header) == ROWS_HEADER
    assert len(rows) == len(expected)
    for row, want in zip(rows, expected, strict=True):
        assert row[:6] == list(want[:6])
        assert float(row[6]) == pytest.approx(want[6], abs=1e-12), row
        assert (row[7] == "") == (want[7] is None), row
        if want[7] is not None:
            assert float(row[7]) == pytest.approx(want[7], abs=1e-12), row
        assert row[8:] == list(want[8:])
        # Floats as repr, so a reader gets back the very float that was scored.
        for cell in (row[3], row[6], row[7]):
            assert cell == "" or cell == repr(float(cell))


def write_rows(path: Path, rows: list[list[str]]) -> Path:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(ROWS_HEADER.split(","))
        writer.writerows(rows)
    return path


def test_rows_are_every_run_of_every_row_in_roster_and_seed_order(tmp_path: Path) -> None:
    rows = tmp_path / "rows.csv"
    markdown = scored(*campaign(tmp_path, reverse=True), "--rows", rows)
    assert "## UC-CHPED: primal integral at one budget and thread count" in markdown
    assert_rows(rows, EXPECTED)
    assert rows.read_text().splitlines()[-1] == (
        "ucp100-48p,48,3,5000.0,exact,,2.0,,SCIP 10.0.0,STAND-IN: x,"
    )


def test_rows_append_adds_this_calls_rows_after_the_files(tmp_path: Path) -> None:
    alone = tmp_path / "alone.csv"
    scored(*campaign(tmp_path), "--rows", alone)
    other = "ucp40,1,10,1.0,cbls,1,0.5,,cbls abc1234,,4"
    built = write_rows(tmp_path / "built.csv", [other.split(",")])
    scored(*campaign(tmp_path), "--rows", built, "--rows-append")
    assert built.read_text() == f"{ROWS_HEADER}\n{other}\n" + alone.read_text().split("\n", 1)[1]


def test_rows_append_refuses_another_header_and_a_row_already_there(tmp_path: Path) -> None:
    rows = tmp_path / "rows.csv"
    rows.write_text("instance,periods\nucp13,1\n")
    assert "columns are not" in refused(*campaign(tmp_path), "--rows", rows, "--rows-append")
    assert rows.read_text() == "instance,periods\nucp13,1\n"
    scored(*campaign(tmp_path), "--rows", rows)
    before = rows.read_text()
    stderr = refused(*campaign(tmp_path), "--rows", rows, "--rows-append")
    assert "has these rows already" in stderr
    assert "('ucp13', '1', 'cbls', '1')" in stderr
    assert rows.read_text() == before
    missing = refused(*campaign(tmp_path), "--rows", tmp_path / "no.csv", "--rows-append")
    assert "no.csv" in missing, missing


def references_file(tmp_path: Path, references: dict[tuple[str, int], list[float]]) -> Path:
    """A `--rows` file with one cbls row per listed reference of each (instance, T)."""
    rows = [
        [name, str(t), "3", repr(ref), "cbls", str(k), "0.0", "", "cbls def5678", "", "4"]
        for (name, t), refs in references.items()
        for k, ref in enumerate(refs, 1)
    ]
    return write_rows(tmp_path / "hook.csv", rows)


JOINT = {("ucp13", 1): [100.0], ("ucp13", 3): [200.0], ("ucp100-48p", 48): [4000.0, 4000.0]}


def test_reference_from_rescores_cbls_alone_at_the_given_references(tmp_path: Path) -> None:
    rows = tmp_path / "rows.csv"
    result = run_score(
        *campaign(tmp_path), "--rows", rows, "--reference-from", references_file(tmp_path, JOINT)
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert "no Markdown tables" in result.stderr
    # At 100: seed 1 is 2 on [0, 1.5), 25/125 on [1.5, 3), seed 2 4/104; at 4000, seed 1 is
    # 1000/5000 from 2 s on and seed 2 6000/10000.
    expected: list[Row] = [
        (
            "ucp13",
            "1",
            "3",
            "100.0",
            "cbls",
            "1",
            (3 + 0.3) / 3,
            200 / 102,
            "cbls abc1234",
            "",
            "4",
        ),
        ("ucp13", "1", "3", "100.0", "cbls", "2", 4 / 104, 400 / 104, "cbls abc1234", "", "4"),
        ("ucp13", "3", "3", "200.0", "cbls", "1", 0.0, 0.0, "cbls abc1234", "", "4"),
        ("ucp13", "3", "3", "200.0", "cbls", "2", 0.0, 0.0, "cbls abc1234", "", "4"),
        ("ucp100-48p", "48", "3", "4000.0", "cbls", "1", 4.2 / 3, 20.0, "cbls abc1234", "", "4"),
        ("ucp100-48p", "48", "3", "4000.0", "cbls", "2", 4.6 / 3, 60.0, "cbls abc1234", "", "4"),
    ]
    assert_rows(rows, expected)


@pytest.mark.parametrize(
    ("references", "reason"),
    [
        ({("ucp13", 1): [100.0], ("ucp13", 3): [200.0]}, "no row for ucp100-48p T=48"),
        ({**JOINT, ("ucp13", 1): [100.0, 100.2]}, "two references"),
        ({**JOINT, ("ucp13", 1): [101.0]}, "above this campaign's own"),
    ],
)
def test_reference_from_refuses_a_reference_it_cannot_score_at(
    tmp_path: Path, references: dict[tuple[str, int], list[float]], reason: str
) -> None:
    rows = tmp_path / "rows.csv"
    given = references_file(tmp_path, references)
    assert reason in refused(*campaign(tmp_path), "--rows", rows, "--reference-from", given)
    assert not rows.exists()


def test_reference_from_needs_rows_and_no_out(tmp_path: Path) -> None:
    given = references_file(tmp_path, JOINT)
    assert "write --rows" in refused(*campaign(tmp_path), "--reference-from", given)
    stderr = refused(
        *campaign(tmp_path),
        "--rows",
        tmp_path / "rows.csv",
        "--reference-from",
        given,
        "--out",
        tmp_path / "t.md",
    )
    assert "no --out" in stderr


def test_rows_need_the_equal_time_inputs(tmp_path: Path) -> None:
    tables = two_seeds_eq(tmp_path)
    stderr = refused(*tables, *ROSTER, *trace_args(tmp_path), "--rows", tmp_path / "rows.csv")
    assert "give --scip and --trace" in stderr


def _no_incumbent_campaign(tmp_path: Path) -> list[object]:
    """`campaign` with no method finding an incumbent on ucp100-48p T=48."""
    tables, traces = [], []
    for s in (1, 2):
        rows = [r for r in seed_rows(s, search_config=EQ_CONFIG) if r["instance"] != "ucp100-48p"]
        rows.append(measured("ucp100-48p", 48, s, None, search_config=EQ_CONFIG))
        tables.append(write_table(tmp_path / f"seed{s}" / "c.csv", rows))
        trace = write_trace(tmp_path / f"trace{s}.csv", s, drop="ucp100-48p")
        with trace.open("a") as fh:
            fh.write("ucp100-48p,48,3,3,7,,0,abc1234\n")  # the closing row, no incumbent
        traces.append(f"--trace={s}:{trace}")
    scip = write_jsonl(tmp_path / "scip.jsonl", complete([]))
    return [*tables, *ROSTER, "--scip", scip, *traces]


def test_a_row_with_no_incumbent_anywhere_has_no_rows(tmp_path: Path) -> None:
    rows_path = tmp_path / "rows.csv"
    stderr = refused(*_no_incumbent_campaign(tmp_path), "--rows", rows_path)
    assert "ucp100-48p T=48 has no incumbent from any method" in stderr
    assert not rows_path.exists()


def test_a_given_reference_scores_a_row_with_no_incumbent_of_its_own(tmp_path: Path) -> None:
    """With no incumbent here, no own reference bounds the given one (#505)."""
    rows_path = tmp_path / "rows.csv"
    given = references_file(tmp_path, JOINT)
    scored(*_no_incumbent_campaign(tmp_path), "--rows", rows_path, "--reference-from", given)
    with rows_path.open(newline="") as fh:
        long = [r for r in csv.DictReader(fh) if r["instance"] == "ucp100-48p"]
    assert [(r["reference"], r["final_gap_pct"]) for r in long] == [("4000.0", ""), ("4000.0", "")]


@pytest.mark.parametrize("which", ["table", "scip", "trace", "reference", "out", "published"])
def test_rows_over_an_input_or_the_published_table_are_refused(tmp_path: Path, which: str) -> None:
    argv = campaign(tmp_path)
    given = references_file(tmp_path, JOINT)
    published = REPO / "benchmarks" / "instances" / "uc-chped" / "comparison.csv"
    target = {
        "table": tmp_path / "seed1" / "c.csv",
        "scip": tmp_path / "scip.jsonl",
        "trace": tmp_path / "trace1.csv",
        "reference": given,
        "out": tmp_path / "t.md",
        "published": published,
    }[which]
    extra = {"reference": ["--reference-from", given], "out": ["--out", target]}.get(which, [])
    before = target.read_bytes() if target.exists() else None
    assert "would overwrite" in refused(*argv, *extra, "--rows", target)
    assert (target.read_bytes() if target.exists() else None) == before
