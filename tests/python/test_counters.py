"""`SearchResult.counters` from Python (#169).

`tests/test_counters.cpp` owns the identities and the portfolio aggregation;
this pins what only a binding gets wrong: a field missing or misnamed, and the
per-generator rows (a bound `std::vector` of a bound struct) as an opaque handle.

Every run is iteration-budgeted with `time_limit = 0.0`, where
`inner_solver_seconds` is deliberately 0.0; asserted below, so a clock read there
fails a test instead of costing determinism.
"""

from cbls import _cbls_core as cbls

ITERATIONS = 5000


def _quadratic() -> "cbls.Model":
    """x + y >= 1 over [-5, 5]^2, minimizing x^2 + y^2. No structured variable."""
    m = cbls.Model()
    x = m.float_var(-5, 5)
    y = m.float_var(-5, 5)
    two = m.constant(2)
    neg1 = m.constant(-1.0)
    one = m.constant(1.0)
    m.add_constraint(m.sum([one, m.prod(neg1, x), m.prod(neg1, y)]))
    m.minimize(m.sum([m.pow_expr(x, two), m.pow_expr(y, two)]))
    m.close()
    return m


def _structured() -> "cbls.Model":
    """A List and a Set, both consumed, so the structural batch has work to do.

    An unconsumed structured variable would leave the sweep with nothing to
    improve and prove nothing about the counters.
    """
    import numpy as np

    m = cbls.Model()
    route = m.list_var(8, "route")
    chosen = m.set_var(10, 3, 6, "chosen")
    cost = np.array([[float((i * 7 + j * 3) % 11) for j in range(8)] for i in range(8)])
    weights = np.array([float((e * 5) % 7) + 1.0 for e in range(10)])
    tour = m.pair_table_sum(route, cost, cyclic=True)
    load = m.lambda_table_sum(chosen, weights)
    m.add_constraint(m.sum([m.constant(-12.0), load]))  # load >= 12
    m.minimize(m.sum([tour, load]))
    m.close()
    return m


def _config() -> "cbls.SearchConfig":
    """FJ batches only: compound moves are on by default, and these tests read
    the FJ-only breakdown (the Novelty test below turns them back on)."""
    config = cbls.SearchConfig()
    config.max_iterations = ITERATIONS
    config.use_compound_moves = False
    return config


def _structural_config() -> "cbls.SearchConfig":
    """Every batch structural, so the assertions below need no luck.

    `batch_iterations` is not bound, so at the default 1000 per batch a
    5000-iteration run has about five batches and a 0.33 structural probability
    could take none. At 1.0, `max_iterations` binds on batches (a structural
    batch charges no GLS iteration; see `budget_exhausted()`).
    """
    config = cbls.SearchConfig()
    config.max_iterations = 300
    config.structural_batch_probability = 1.0
    return config


def test_batch_buckets_sum_to_the_batch_count() -> None:
    """The identity a reader of the breakdown relies on, read through the binding."""
    result = cbls.solve(_quadratic(), 0.0, 42, config=_config())
    counters = result.counters
    assert counters.batches > 0
    assert (
        counters.fj_batches
        + counters.novelty_batches
        + counters.structural_batches
        + counters.fpr_batches
        == counters.batches
    )
    assert counters.fpr_batches == 0, "FPR is off by default"
    # A scalar model runs feasibility-jump batches and nothing else.
    assert counters.fj_batches == counters.batches


def test_per_generator_rows_are_readable() -> None:
    """`by_generator` comes back as a list of named rows, not an opaque handle."""
    result = cbls.solve(_structured(), 0.0, 42, config=_structural_config())
    counters = result.counters
    assert counters.structural_batches == counters.batches > 0
    rows = list(counters.by_generator)
    assert len(rows) == 2, "one built-in generator per structured variable"
    for row in rows:
        assert isinstance(row.name, str)
        assert row.name
        assert row.moves_accepted <= row.moves_tried
    assert counters.structural_moves_tried == sum(r.moves_tried for r in rows)
    assert counters.structural_moves_accepted == sum(r.moves_accepted for r in rows)
    assert counters.structural_moves_tried > 0


def test_inner_solver_is_counted_but_not_timed_without_a_clock() -> None:
    """The gate from include/cbls/counters.h, asserted from the side that reads it."""
    result = cbls.solve(_quadratic(), 0.0, 42, hook=cbls.FloatIntensifyHook(), config=_config())
    assert result.counters.inner_solver_calls > 0
    assert result.counters.inner_solver_seconds == 0.0
    # FloatIntensifyHook does not opt in to infeasible batches (#454).
    assert result.counters.inner_solver_infeasible_calls == 0


def test_a_single_solve_reports_no_portfolio_restarts() -> None:
    """A solve cannot restart itself; only the portfolio's worker loop can."""
    result = cbls.solve(_quadratic(), 0.0, 42, config=_config())
    assert result.counters.portfolio_restarts == 0


def test_a_single_solve_reports_no_shared_bound_engagement() -> None:
    """#179's four counters are bound under their C++ names, and a single solve,
    which has no pool and so no global best to be behind, reports none."""
    counters = cbls.solve(_quadratic(), 0.0, 42, config=_config()).counters
    assert counters.shared_bound_tightenings == 0
    assert counters.own_best_behind_global == 0
    assert counters.bound_behind_global_batches == 0
    assert counters.bound_behind_global_seconds == 0.0


def test_batch_kind_enum_is_bound() -> None:
    """The names a Python reader uses to talk about the buckets."""
    members = {
        cbls.BatchKind.FeasibilityJump,
        cbls.BatchKind.NoveltyJump,
        cbls.BatchKind.Structural,
        cbls.BatchKind.FixPropagateRepair,
    }
    assert len(members) == 4, "a duplicated enum value would collapse this set"


def test_fpr_batch_config_round_trips_and_runs_fpr_batches() -> None:
    """The FPR config fields (#430) are bound under their C++ names and read.

    At probability 1 every batch is a fix-propagate-repair batch; outside
    [0, 1] solve() refuses the config rather than drawing against it.
    """
    import pytest

    config = _config()
    assert config.fpr_batch_probability == 0.0, "off by default"
    assert config.fpr_worker == 0
    config.fpr_batch_probability = 1.0
    config.fpr_worker = 3
    assert (config.fpr_batch_probability, config.fpr_worker) == (1.0, 3)
    counters = cbls.solve(_quadratic(), 0.0, 42, config=config).counters
    assert counters.fpr_batches == counters.batches > 0
    assert counters.fpr_setup_seconds == 0.0, "a clockless run reads no clock"

    # Unchecked, so a negative worker must still select a portfolio entry.
    config.fpr_worker = -7
    counters = cbls.solve(_quadratic(), 0.0, 42, config=config).counters
    assert counters.fpr_batches == counters.batches > 0

    config.fpr_batch_probability = 1.5
    with pytest.raises(ValueError, match="fpr_batch_probability"):
        cbls.solve(_quadratic(), 0.0, 42, config=config)


def test_lns_repair_fpr_config_round_trips() -> None:
    """The LNS repair's FPR switch (#432) is bound under its C++ name, off by default."""
    config = _config()
    assert config.lns_repair_fpr is False
    config.lns_repair_fpr = True
    assert config.lns_repair_fpr is True
    config.lns_repair_fpr = False
    assert config.lns_repair_fpr is False


def test_fpr_dag_propagation_config_round_trips() -> None:
    """The FPR batch's DAG-row propagation (#424) is bound under its C++ name, off by default."""
    config = _config()
    assert config.fpr_dag_propagation is False
    config.fpr_dag_propagation = True
    assert config.fpr_dag_propagation is True
    config.fpr_dag_propagation = False
    assert config.fpr_dag_propagation is False


def test_diversify_workers_config_round_trips() -> None:
    """The portfolio's per-worker variants (#474) are bound under their C++ name, off by default."""
    config = _config()
    assert config.diversify_workers is False
    config.diversify_workers = True
    assert config.diversify_workers is True
    config.diversify_workers = False
    assert config.diversify_workers is False


def test_float_start_jitter_config_round_trips_and_is_range_checked() -> None:
    """The Float start jitter (#474) is bound under its C++ name, 0 by default, in [0, 1]."""
    import pytest

    config = _config()
    assert config.float_start_jitter == 0.0
    config.float_start_jitter = 0.5
    assert config.float_start_jitter == 0.5
    cbls.solve(_quadratic(), 0.0, 42, config=config)
    for bad in (-0.1, 1.5, float("nan")):
        config.float_start_jitter = bad
        with pytest.raises(ValueError, match="float_start_jitter"):
            cbls.solve(_quadratic(), 0.0, 42, config=config)


def test_counters_are_read_only() -> None:
    """They report a finished run; a writable field would be a way to falsify it."""
    import pytest

    result = cbls.solve(_quadratic(), 0.0, 42, config=_config())
    with pytest.raises(AttributeError):
        result.counters.batches = 0  # type: ignore[misc]  # read-only, on purpose


def test_novelty_engagement_is_readable() -> None:
    """The Novelty counters (#209) come back under their C++ names, and count.

    `novelty_jump_probability = 1.0` makes every scalar batch a Novelty batch,
    so the run cannot pass without the Novelty half having worked. With it off
    they must all stay 0: a Novelty batch is the only thing that writes them.
    """
    on = _config()
    on.use_compound_moves = True
    on.novelty_jump_probability = 1.0
    # A Novelty batch charges 3 GLS iterations per move (#209), so this budget
    # ends the run within a batch or so; one is all the assertion needs.
    on.max_iterations = 20
    counters = cbls.solve(_quadratic(), 0.0, 42, config=on).counters
    assert counters.novelty_batches == counters.batches > 0
    assert counters.novelty_moves > 0
    assert 0 <= counters.novelty_commits <= counters.novelty_moves
    assert counters.novelty_weight_bumps >= 0

    off = cbls.solve(_quadratic(), 0.0, 42, config=_config()).counters
    assert (off.novelty_moves, off.novelty_commits, off.novelty_weight_bumps) == (0, 0, 0)


def test_cone_cache_walks_are_counted_and_the_cap_moves_them_to_fallback() -> None:
    """The cone cache's counters (#271) come back under their C++ names.

    A float-only model walks one variable at a time, so with the default cap
    every walk the run makes reads a cached cone; with `cone_cache_bytes = 0`
    every one of them falls back to collecting it. The cap changes no
    trajectory, so the iterations and the objective come out the same.
    """
    cached = cbls.solve(_quadratic(), 0.0, 42, config=_config())
    off_config = _config()
    off_config.cone_cache_bytes = 0
    uncached = cbls.solve(_quadratic(), 0.0, 42, config=off_config)

    assert cached.counters.cone_cache_walks > 0
    assert cached.counters.cone_fallback_walks == 0
    assert uncached.counters.cone_cache_walks == 0
    assert uncached.counters.cone_fallback_walks == cached.counters.cone_cache_walks
    assert uncached.iterations == cached.iterations
    assert uncached.objective == cached.objective
