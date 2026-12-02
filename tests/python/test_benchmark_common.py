"""Tests for `benchmarks/common/`: the job runner, durable records, provenance.

Each benchmark driver's own tests pin its policy -- what it skips, what a failure
records. These pin the mechanics every driver runs through, once.
"""

from __future__ import annotations

import math
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from benchmarks.common import jobs
from benchmarks.common.jobs import (
    LockHeldError,
    cpuset_problems,
    parse_cpu_list,
    run_jobs,
    run_process,
    wallclock_lock,
    with_cpuset,
    with_memory_limit,
)
from benchmarks.common.provenance import (
    build_dir_problems,
    cmake_cache,
    commit_sha,
    cpu_cores,
    cpu_model,
    machine_record,
    modified_paths,
)
from benchmarks.common.records import (
    atomic_write,
    csv_number,
    read_json_object,
    repair_torn_tail,
    stamp_refusal,
    write_json,
)
from benchmarks.common.stats import sign_test_p, t975

# --- jobs: one process ----------------------------------------------------------


def test_with_memory_limit_is_a_no_op_without_a_limit() -> None:
    assert with_memory_limit(["prog", "--flag"], None) == ["prog", "--flag"]
    assert with_memory_limit(["prog"], 0) == ["prog"]


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="`ulimit -v` (the memory cap) is Linux-only; macOS's sh refuses it (#355)",
)
def test_with_memory_limit_actually_caps_the_child() -> None:
    # Asserting on the wrapper's shape would pass even if the quoting were wrong,
    # so run it and ask the child what its own limit is. 2 GB in KiB.
    outcome = run_process(["/bin/sh", "-c", "ulimit -v"], mem_limit_gb=2.0)
    assert outcome.stdout.strip() == str(2 * 1024 * 1024)


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="`ulimit -v` (the memory cap) is Linux-only; macOS's sh refuses it (#355)",
)
def test_with_memory_limit_preserves_arguments_containing_spaces() -> None:
    outcome = run_process(["/bin/echo", "two words", "--flag=a b"], mem_limit_gb=1.0)
    assert outcome.stdout.rstrip("\n") == "two words --flag=a b"


#: Both ways `run_process` reaps a child must keep the same contract.
REAPERS = pytest.mark.parametrize("measure", [False, True], ids=["plain", "measured"])


@REAPERS
def test_a_timeout_is_an_outcome_not_an_exception(tmp_path: Path, measure: bool) -> None:
    """The caller branches on it to write the record a killed job needs; an
    exception would be one a new caller could forget to catch."""
    outcome = run_process(
        ["/bin/sleep", "10"], timeout=0.2, log=tmp_path / "job.log", measure=measure
    )
    assert outcome.timed_out
    assert outcome.returncode == -9
    assert outcome.elapsed < 5.0
    assert (tmp_path / "job.log").read_text() == ""


@REAPERS
def test_a_failed_process_still_leaves_its_log(tmp_path: Path, measure: bool) -> None:
    """The failed run is the one whose log gets read."""
    log = tmp_path / "job.log"
    command = ["/bin/sh", "-c", "echo out; echo err >&2; exit 3"]
    outcome = run_process(command, log=log, measure=measure)
    assert outcome.returncode == 3
    assert not outcome.timed_out
    assert log.read_text() == "out\nerr\n"


@REAPERS
def test_a_signalled_child_reports_the_signal_as_a_negative_returncode(measure: bool) -> None:
    outcome = run_process(["/bin/sh", "-c", "kill -9 $$"], measure=measure)
    assert outcome.returncode == -9
    assert not outcome.timed_out


@REAPERS
@pytest.mark.parametrize("own_session", [True, False])
def test_own_session_is_what_keeps_a_ctrl_c_off_the_child(own_session: bool, measure: bool) -> None:
    """Without its own session a Ctrl-C at the driver reaches every in-flight
    child, and each leaves a failure record resume then treats as done."""
    probe = "import os; print(os.getsid(0))"
    outcome = run_process([sys.executable, "-c", probe], own_session=own_session, measure=measure)
    assert (int(outcome.stdout) != os.getsid(0)) is own_session


def test_cpu_seconds_counts_what_the_child_burned_not_its_wall_time() -> None:
    """CPU over wall is the number of cores a run used (#240); a sleeping child
    with the same wall time must not read as a busy one."""
    spin = "import time\nend = time.process_time() + 0.3\nwhile time.process_time() < end: pass"
    busy = run_process([sys.executable, "-c", spin], measure=True)
    idle = run_process([sys.executable, "-c", "import time; time.sleep(0.3)"], measure=True)
    assert busy.cpu_seconds is not None and idle.cpu_seconds is not None
    assert busy.cpu_seconds >= 0.3
    assert idle.cpu_seconds < busy.cpu_seconds - 0.2


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="`ulimit -v` (the memory cap) is Linux-only; macOS's sh refuses it (#355)",
)
def test_cpu_seconds_includes_the_grandchildren_a_wrapper_reaped() -> None:
    """A solver behind a wrapper (the memory cap's shell) burns its CPU in a
    grandchild; `wait4` folds it in once the wrapper has waited for it."""
    spin = "import time\nend = time.process_time() + 0.3\nwhile time.process_time() < end: pass"
    outcome = run_process(
        ["/bin/sh", "-c", f'"{sys.executable}" -c "$1"; true', "sh", spin],
        mem_limit_gb=4.0,
        measure=True,
    )
    assert outcome.cpu_seconds is not None
    assert outcome.cpu_seconds >= 0.3


def test_peak_rss_is_the_childs_own_high_water_mark() -> None:
    touch = "b = bytearray(64 * 1024 * 1024)\nfor i in range(0, len(b), 4096): b[i] = 1"
    outcome = run_process([sys.executable, "-c", touch], measure=True)
    assert outcome.peak_rss_kib is not None
    assert outcome.peak_rss_kib >= 64 * 1024


def test_with_cpuset_is_a_no_op_without_a_set() -> None:
    assert with_cpuset(["prog", "--flag"], None) == ["prog", "--flag"]
    assert with_cpuset(["prog"], []) == ["prog"]


@pytest.mark.skipif(sys.platform != "linux", reason="taskset (the CPU pin) is Linux-only (#355)")
def test_cpuset_pins_the_child_to_exactly_that_set() -> None:
    """Asked of the child, as for the memory cap: the wrapper's shape would pass
    even if `taskset` never ran."""
    cpu = min(jobs.allowed_cpus())
    probe = "import os; print(sorted(os.sched_getaffinity(0)))"
    outcome = run_process([sys.executable, "-c", probe], cpuset=[cpu], mem_limit_gb=4.0)
    assert outcome.returncode == 0, outcome.stderr
    assert outcome.stdout.strip() == f"[{cpu}]"


@pytest.mark.parametrize(
    ("text", "cpus"),
    [("0", [0]), ("0,2,4,6", [0, 2, 4, 6]), ("0-1\n", [0, 1]), ("1,4-6", [1, 4, 5, 6])],
)
def test_parse_cpu_list_reads_the_kernel_format(text: str, cpus: list[int]) -> None:
    assert parse_cpu_list(text) == cpus


@pytest.mark.parametrize("text", ["", "a", "3-1", "-1", "0,0", "0-2,1"])
def test_parse_cpu_list_refuses_what_would_pin_fewer_cores_than_named(text: str) -> None:
    with pytest.raises(ValueError):
        parse_cpu_list(text)


def _machine(sys_cpu: Path, siblings: dict[int, str]) -> Path:
    """A made-up `/sys/devices/system/cpu`: each CPU's thread_siblings_list."""
    for cpu, listed in siblings.items():
        topology = sys_cpu / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(listed + "\n")
    return sys_cpu


def test_physical_cores_counts_smt_siblings_once(tmp_path: Path) -> None:
    sys_cpu = _machine(tmp_path, {0: "0-1", 1: "0-1", 2: "2-3", 3: "2-3"})
    assert jobs.physical_cores({0, 1, 2, 3}, sys_cpu) == 2
    assert jobs.physical_cores({0, 2}, sys_cpu) == 2
    assert jobs.physical_cores({0, 1}, sys_cpu) == 1
    assert jobs.physical_cores({0, 4}, sys_cpu) is None


def test_cpuset_problems_names_smt_siblings_and_unreadable_topology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs, "allowed_cpus", lambda: {0, 1, 2, 3})
    sys_cpu = _machine(tmp_path, {0: "0-1", 1: "0-1", 2: "2-3", 3: "2-3"})
    assert cpuset_problems([0, 2], sys_cpu) == []
    assert cpuset_problems([0, 1], sys_cpu) == [
        "CPU 0 shares a physical core with [1]",
        "CPU 1 shares a physical core with [0]",
    ]
    (sys_cpu / "cpu2" / "topology" / "thread_siblings_list").unlink()
    [problem] = cpuset_problems([0, 2], sys_cpu)
    assert problem.startswith("cannot read CPU 2's SMT siblings")


def test_cpuset_problems_refuses_cpus_outside_this_process_affinity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`taskset` would fail on them only once the first job ran."""
    monkeypatch.setattr(jobs, "allowed_cpus", lambda: {0, 1})
    sys_cpu = _machine(tmp_path, {0: "0", 4: "4"})
    assert cpuset_problems([0, 4], sys_cpu) == [
        "CPUs [4] are not in this process's affinity [0, 1]"
    ]


# --- jobs: a plan ---------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 3])
def test_every_job_runs_off_the_callers_thread(workers: int) -> None:
    """A Ctrl-C lands on the caller's thread. A job running there dies inside
    `subprocess.run` with no record; a job on a pool thread is waited for."""
    caller = threading.get_ident()
    threads = list(
        run_jobs([1, 2], lambda _: threading.get_ident(), workers=workers, serial_tail=[3])
    )
    assert caller not in threads


def test_the_batch_runs_bounded_in_plan_order_and_the_tail_runs_alone() -> None:
    lock = threading.Lock()
    inflight: list[int] = []
    peak_batch = 0
    tail_overlap: list[int] = []
    # The first three batch jobs meet at a barrier, so three-at-once is proven
    # rather than hoped for from a sleep; a serial run breaks it within the timeout.
    barrier = threading.Barrier(3, timeout=10)

    def run_one(job: int) -> int:
        nonlocal peak_batch
        with lock:
            inflight.append(job)
            if job >= 100 and len(inflight) > 1:
                tail_overlap.append(job)
            if job < 100:
                peak_batch = max(peak_batch, len(inflight))
        if job < 3:
            barrier.wait()
        else:
            time.sleep(0.02)
        with lock:
            inflight.remove(job)
        return job

    results = list(run_jobs(range(8), run_one, workers=3, serial_tail=[100, 101]))
    assert results == [*range(8), 100, 101]
    assert peak_batch == 3
    assert tail_overlap == [], "a large job ran beside another job"


# --- records --------------------------------------------------------------------


def test_an_interrupted_write_leaves_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`open(path, "w")` truncates before the first byte: a kill there replaces a
    published table with nothing, at exit 0."""
    path = tmp_path / "table.csv"
    path.write_text("the published table\n")

    def die(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", die)
    with pytest.raises(KeyboardInterrupt):
        atomic_write(path, "half a new table")
    assert path.read_text() == "the published table\n"


def test_an_atomic_write_is_byte_exact_and_leaves_nothing_beside_it(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    atomic_write(path, "a,b\r\nc,d\n")
    assert path.read_bytes() == b"a,b\r\nc,d\n"
    assert [p.name for p in tmp_path.iterdir()] == ["table.csv"]


@pytest.mark.parametrize(
    "contents",
    ['{"status": "feas', b"\xff\xfe\x00binary", "[1, 2]"],
    ids=["truncated-by-a-kill", "corrupted-to-binary", "not-an-object"],
)
def test_a_record_a_kill_could_have_left_reads_as_absent(
    tmp_path: Path, contents: str | bytes
) -> None:
    path = tmp_path / "inst.json"
    if isinstance(contents, bytes):
        path.write_bytes(contents)
    else:
        path.write_text(contents)
    assert read_json_object(path) is None
    assert read_json_object(tmp_path / "absent.json") is None


def test_write_json_round_trips_and_creates_its_directory(tmp_path: Path) -> None:
    path = tmp_path / "fresh" / "cbls" / "inst.json"
    write_json(path, {"b": 1, "a": None})
    assert path.read_text() == '{\n  "a": null,\n  "b": 1\n}\n'
    assert read_json_object(path) == {"a": None, "b": 1}


def test_a_torn_final_line_is_dropped_once(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    path.write_text("instance,arm,seed\na,control,1\nb,control,")
    assert repair_torn_tail(path) is True
    assert path.read_text() == "instance,arm,seed\na,control,1\n"
    assert repair_torn_tail(path) is False
    assert repair_torn_tail(tmp_path / "absent.csv") is False


def test_a_stamp_refuses_only_a_resume_into_another_configuration(tmp_path: Path) -> None:
    path = tmp_path / "stamp.txt"

    def refusal(stamp: str, resume: bool = True) -> str | None:
        return stamp_refusal(path, stamp, resume=resume, label="kept", advice="Start over.")

    assert refusal("commit=a\n") is None  # fresh: stamped
    assert refusal("commit=a\n") is None  # matching
    assert refusal("commit=b\n") == (
        f"{path} was written by a different configuration:\n"
        "--- kept ---\ncommit=a\n--- now ---\ncommit=b\nStart over."
    )
    assert path.read_text() == "commit=a\n", "a refused stamp must not be overwritten"
    # Not resuming is starting over, so the stamp is rewritten rather than checked.
    assert refusal("commit=b\n", resume=False) is None
    assert path.read_text() == "commit=b\n"


@pytest.mark.parametrize(
    ("cell", "finite"),
    [("1.5", 1.5), ("-0", 0.0), ("NaN", None), ("", None), ("  ", None), (None, None), ("x", None)],
)
def test_a_cell_with_no_value_is_nan_never_zero(cell: str | None, finite: float | None) -> None:
    value = csv_number(cell)
    assert value == finite if finite is not None else value != value


# --- provenance -----------------------------------------------------------------


def _git(repo: Path, *argv: str) -> None:
    subprocess.run(["git", *argv], cwd=repo, check=True, capture_output=True)


def test_the_commit_is_marked_dirty_only_for_modified_tracked_files(tmp_path: Path) -> None:
    """A plain SHA from a modified checkout claims a reproducibility the result
    does not have; an untracked scratch file says nothing about the code.

    Runs `git init` and `git add`, which is safe only because conftest's autouse
    fixture strips the GIT_* variables a hook exports.
    """
    _git(tmp_path, "init", "-q")
    (tmp_path / "engine.cpp").write_text("int main() {}\n")
    _git(tmp_path, "add", "engine.cpp")
    identity = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    _git(tmp_path, *identity, "-c", "core.hooksPath=/dev/null", "commit", "-qm", "c")

    clean = commit_sha(tmp_path)
    assert len(clean) == 7 and all(c in "0123456789abcdef" for c in clean)
    # `git describe` would now print `v1`: the recorded shape must not change the
    # day the repository gains its first tag.
    _git(tmp_path, "tag", "v1")
    assert commit_sha(tmp_path) == clean
    (tmp_path / "scratch.txt").write_text("untracked\n")
    assert commit_sha(tmp_path) == clean
    (tmp_path / "engine.cpp").write_text("int main() { return 1; }\n")
    assert commit_sha(tmp_path) == f"{clean}-dirty"


def test_ignored_paths_do_not_mark_the_commit_dirty_and_nothing_else_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ignore` exempts exactly the named files: a driver's own published output (#123).

    Named relative to another directory, with a space and a non-ASCII byte in it --
    the line-format porcelain would C-quote that name and match nothing -- and a
    rename onto an ignored name still counts, because the file it came from moved.
    """
    _git(tmp_path, "init", "-q")
    (tmp_path / "engine.cpp").write_text("int main() {}\n")
    (tmp_path / "out dir").mkdir()
    table = tmp_path / "out dir" / "table é.csv"
    table.write_text("old\n")
    (tmp_path / "notes.csv").write_text("n\n")
    _git(tmp_path, "add", ".")
    identity = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    _git(tmp_path, *identity, "-c", "core.hooksPath=/dev/null", "commit", "-qm", "c")
    clean = commit_sha(tmp_path)

    table.write_text("published\n")
    assert commit_sha(tmp_path) == f"{clean}-dirty"  # the default ignores nothing
    monkeypatch.chdir(tmp_path / "out dir")
    assert commit_sha(tmp_path, ignore=[Path("table é.csv")]) == clean
    monkeypatch.chdir(tmp_path)
    (tmp_path / "engine.cpp").write_text("int main() { return 1; }\n")
    assert commit_sha(tmp_path, ignore=[table]) == f"{clean}-dirty"
    _git(tmp_path, "checkout", "--", "engine.cpp")
    assert commit_sha(tmp_path, ignore=[table]) == clean

    # A run record is untracked until its first publish is committed, so a
    # rename onto its name is a status entry naming both paths.
    record = tmp_path / "out dir" / "table é.run.json"
    _git(tmp_path, "mv", "notes.csv", "out dir/table é.run.json")
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert any(line.startswith("R  notes.csv -> ") for line in status.splitlines()), status
    assert commit_sha(tmp_path, ignore=[table, record]) == f"{clean}-dirty"
    assert modified_paths(tmp_path, ignore=[table, record]) == [
        "notes.csv -> out dir/table é.run.json"
    ]


def _commit_all(repo: Path, message: str = "c") -> None:
    _git(repo, "add", "-A")
    identity = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    _git(repo, *identity, "-c", "core.hooksPath=/dev/null", "commit", "-qm", message)


def test_a_rename_between_two_ignored_names_is_ignored_and_nothing_beside_it(
    tmp_path: Path,
) -> None:
    """Both halves of a rename entry are read as one entry, not as two (#123)."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "engine.cpp").write_text("int main() {}\n")
    (tmp_path / "comparison.csv").write_text("published\n")
    _commit_all(tmp_path)
    clean = commit_sha(tmp_path)
    ignore = [tmp_path / "comparison.csv", tmp_path / "comparison_seeds.csv"]
    _git(tmp_path, "mv", "comparison.csv", "comparison_seeds.csv")
    assert modified_paths(tmp_path) == ["comparison.csv -> comparison_seeds.csv"]
    assert commit_sha(tmp_path, ignore=ignore) == clean
    (tmp_path / "engine.cpp").write_text("int main() { return 1; }\n")
    assert modified_paths(tmp_path, ignore=ignore) == ["engine.cpp"]
    assert commit_sha(tmp_path, ignore=ignore) == f"{clean}-dirty"


def test_an_ignored_name_that_is_a_symlink_does_not_exempt_its_target(tmp_path: Path) -> None:
    """Git tracks the link, so an edit to its target is an edit to the target's own path."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "x.cpp").write_text("int x;\n")
    (tmp_path / "inst").mkdir()
    (tmp_path / "inst" / "comparison.csv").symlink_to(Path("..") / "src" / "x.cpp")
    _commit_all(tmp_path)
    clean = commit_sha(tmp_path)
    (tmp_path / "src" / "x.cpp").write_text("int x = 1;\n")
    link = tmp_path / "inst" / "comparison.csv"
    assert commit_sha(tmp_path, ignore=[link]) == f"{clean}-dirty"


def test_an_unmerged_ignored_file_still_counts(tmp_path: Path) -> None:
    """A conflict in a published table is not output the driver wrote."""
    _git(tmp_path, "init", "-q", "-b", "main")
    table = tmp_path / "comparison.csv"
    table.write_text("base\n")
    _commit_all(tmp_path)
    _git(tmp_path, "checkout", "-q", "-b", "other")
    table.write_text("other\n")
    _commit_all(tmp_path)
    _git(tmp_path, "checkout", "-q", "main")
    table.write_text("main\n")
    _commit_all(tmp_path)
    merged = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "merge", "-q", "other"],
        cwd=tmp_path,
        capture_output=True,
        check=False,
    )
    assert merged.returncode != 0
    assert modified_paths(tmp_path, ignore=[table]) == ["comparison.csv"]
    assert commit_sha(tmp_path, ignore=[table]).endswith("-dirty")


def _cache(tmp_path: Path, entries: str) -> Path:
    build = tmp_path / "build"
    build.mkdir(exist_ok=True)
    (build / "CMakeCache.txt").write_text(
        "// a comment line that is not a cache entry\nCMAKE_PROJECT_NAME:STATIC=cbls\n" + entries
    )
    return build


RELEASE_HERE = "CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_HOME_DIRECTORY:INTERNAL={home}\n"


@pytest.mark.parametrize(
    ("extra", "refusal"),
    [
        ("", None),
        # An ordinary gated build records both options empty/OFF; that must pass.
        ("CBLS_SANITIZE:STRING=\nCBLS_PROFILE:BOOL=OFF\n", None),
        # CBLS_SANITIZE is a sticky cache entry that leaves CMAKE_BUILD_TYPE=Release,
        # so the Release check alone would pass a build measured several-fold slow.
        ("CBLS_SANITIZE:STRING=address,undefined\n", "CBLS_SANITIZE=address,undefined"),
        ("CBLS_PROFILE:BOOL=ON\n", "CBLS_PROFILE=ON"),
        # Read the way CMake's if() reads them (#146): every false constant, in
        # any case, is off; anything else CMakeLists.txt would switch on.
        ("CBLS_SANITIZE:STRING=OFF\nCBLS_PROFILE:BOOL=no\n", None),
        ("CBLS_SANITIZE:STRING=x-NOTFOUND\nCBLS_PROFILE:BOOL=Ignore\n", None),
        ("CBLS_PROFILE:BOOL=yes\n", "CBLS_PROFILE=yes"),
    ],
    ids=[
        "release",
        "options-off",
        "sanitizer",
        "frame-pointers",
        "cmake-false-constants",
        "cmake-notfound-and-ignore",
        "cmake-true-spelling",
    ],
)
def test_a_build_dir_is_refused_for_what_it_would_measure(
    tmp_path: Path, extra: str, refusal: str | None
) -> None:
    home = (tmp_path / "checkout").resolve()
    build = _cache(tmp_path, RELEASE_HERE.format(home=home) + extra)
    problems = build_dir_problems(build, cmake_cache(build), home)
    assert problems == [] if refusal is None else any(refusal in p for p in problems)


@pytest.mark.parametrize(
    ("entries", "refusal"),
    [
        (None, "CMakeCache.txt not found"),
        ("CMAKE_BUILD_TYPE:STRING=Debug\n", "not Release"),
        # The SHA is read from this checkout; the binary must come from it too.
        (RELEASE_HERE.format(home="/elsewhere"), "was configured from"),
        # Skipping the comparison when the entry is absent would pass it (#146).
        ("CMAKE_BUILD_TYPE:STRING=Release\n", "has no CMAKE_HOME_DIRECTORY"),
    ],
    ids=["unconfigured", "debug", "another-checkout", "no-home-directory"],
)
def test_a_build_dir_is_refused_for_what_it_is(
    tmp_path: Path, entries: str | None, refusal: str
) -> None:
    build = tmp_path / "build" if entries is None else _cache(tmp_path, entries)
    problems = build_dir_problems(build, cmake_cache(build), tmp_path / "checkout")
    assert any(refusal in p for p in problems)


def test_the_cpu_model_is_read_from_cpuinfo_and_absent_off_linux(tmp_path: Path) -> None:
    """`platform.processor()` is just the architecture on Linux; the model is what's wanted."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nvendor_id\t: AuthenticAMD\n"
        "model name\t: AMD Ryzen 5 5600H with Radeon Graphics\nprocessor\t: 1\n"
    )
    assert cpu_model(cpuinfo) == "AMD Ryzen 5 5600H with Radeon Graphics"
    assert cpu_model(tmp_path / "absent") is None
    cpuinfo.write_text("processor\t: 0\n")
    assert cpu_model(cpuinfo) is None


def _cpuinfo_block(processor: int, physical: int, core: int) -> str:
    return (
        f"processor\t: {processor}\nmodel name\t: AMD Ryzen 9 3950X 16-Core Processor\n"
        f"physical id\t: {physical}\nsiblings\t: 4\ncore id\t\t: {core}\ncpu cores\t: 2\n"
    )


def test_cpu_cores_counts_each_physical_core_once_across_sockets(tmp_path: Path) -> None:
    """Two sockets of two cores, each core with two SMT siblings: 8 threads, 4 cores."""
    blocks = [
        _cpuinfo_block(p, physical, core)
        for p, (physical, core) in enumerate(
            [(0, 0), (0, 1), (1, 0), (1, 1), (0, 0), (0, 1), (1, 0), (1, 1)]
        )
    ]
    cpuinfo = tmp_path / "cpuinfo"
    # The last block has no blank line after it: the file's end closes it too.
    cpuinfo.write_text("\n".join(blocks))
    assert cpu_cores(cpuinfo) == 4
    cpuinfo.write_text("\n".join(blocks[:5]) + "\n")
    assert cpu_cores(cpuinfo) == 4
    cpuinfo.write_text("\n".join(blocks[:3]) + "\n")
    assert cpu_cores(cpuinfo) == 3


def test_cpu_cores_is_absent_without_a_topology_or_a_file(tmp_path: Path) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    # Many ARM kernels: processor blocks with no physical id or core id.
    cpuinfo.write_text("processor\t: 0\nBogoMIPS\t: 48.00\n\nprocessor\t: 1\nBogoMIPS\t: 48.00\n")
    assert cpu_cores(cpuinfo) is None
    # A core id in one block and a physical id in another is no pair.
    cpuinfo.write_text("processor\t: 0\ncore id\t: 0\n\nprocessor\t: 1\nphysical id\t: 0\n")
    assert cpu_cores(cpuinfo) is None
    assert cpu_cores(tmp_path / "absent") is None
    cpuinfo.write_bytes(b"physical id\t: \xff\n")
    assert cpu_cores(cpuinfo) is None


def test_the_machine_record_counts_cores_and_threads_apart() -> None:
    record = machine_record()
    assert record["cpu_cores"] == cpu_cores()
    assert record["cpu_count"] == os.cpu_count()


# --- the machine-wide wall-clock lock ---------------------------------------------


def test_the_wallclock_lock_is_one_fixed_path_not_xdg_state_home() -> None:
    """Two shells with different $XDG_STATE_HOME must still find one lock."""
    assert (
        Path.home() / ".local" / "state" / "cbls" / f"wallclock-{socket.gethostname()}.lock"
        == jobs.WALLCLOCK_LOCK
    )


def test_the_wallclock_lock_refuses_a_second_holder_and_ignores_xdg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "fixed" / "wallclock.lock"
    monkeypatch.setattr(jobs, "WALLCLOCK_LOCK", lock)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    with (
        wallclock_lock("first"),
        pytest.raises(LockHeldError, match=r"holds .*\(pid=\d+ first\)"),
        wallclock_lock("second"),
    ):
        pass
    assert lock.exists()
    assert not (tmp_path / "xdg").exists()
    with wallclock_lock("third"):
        pass  # released when the first holder's context exited


@pytest.mark.parametrize(
    ("better", "worse", "p"),
    [(0, 0, 1.0), (5, 5, 1.0), (3, 3, 1.0), (5, 0, 2 / 32), (10, 0, 2 / 1024)],
)
def test_the_sign_test_is_exact_and_two_sided(better: int, worse: int, p: float) -> None:
    assert sign_test_p(better, worse) == p
    assert sign_test_p(worse, better) == p


def test_the_sign_test_needs_more_than_a_bare_majority() -> None:
    """Two instances one way and one the other is not a direction."""
    assert sign_test_p(2, 1) > 0.05


def test_the_sign_test_does_not_overflow_past_a_float_power_of_two() -> None:
    # A float 2**n raises OverflowError past n = 1023.
    assert sign_test_p(1000, 1000) == pytest.approx(1.0, abs=0.03)
    assert sign_test_p(2000, 0) == 0.0


@pytest.mark.parametrize(
    ("df", "multiplier"),
    [
        # df = 2 at three seeds: 4.30, not the normal 1.96 or a flat 2.0.
        (1, 12.706),
        (2, 4.303),
        (7, 2.365),
        (9, 2.262),
        # Off the tabulated points, and past the last, the next LOWER df's value:
        # the wider band. df 11-14 once fell off the table and returned 1.96.
        (11, 2.228),
        (14, 2.228),
        (50, 2.021),
        (1000, 2.000),
    ],
)
def test_the_student_multiplier_never_narrows_below_the_next_lower_df(
    df: int, multiplier: float
) -> None:
    assert t975(df) == multiplier
    assert t975(df) > 1.96


def test_the_student_multiplier_is_nan_without_degrees_of_freedom() -> None:
    assert math.isnan(t975(0))
