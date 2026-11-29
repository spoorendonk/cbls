// Tests for the cooperative portfolio: live solution sharing, restart from the
// shared pool, and the "no idle worker while budget remains" property.
//
// The first test here is the load-bearing one. Everything the portfolio gained
// is reached through `SearchCoordination*`, and every benchmark runner -- and
// the MIPfeas same-algorithm comparison that rests on them -- calls
// `cbls::solve()` with that pointer null. So the first thing to pin is that a
// null pointer leaves the trajectory exactly what it was.

#include "libstdcxx_rng.h"
#include "test_models.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <cbls/cbls.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace cbls;
using cbls_test::integer_model;
using cbls_test::quadratic_model;

// ---------------------------------------------------------------------------
// The invariant that protects every benchmark
// ---------------------------------------------------------------------------

TEST_CASE("a null SearchCoordination leaves the search bit-identical", "[parallel][coord]") {
    // Iteration-budgeted, no wall clock: solve() reads no clock at all on this
    // path, so two runs at the same seed are bit-reproducible and any
    // divergence is the code change, not the machine.
    SearchConfig config;
    config.max_iterations = 20000;

    Model a = quadratic_model();
    const SearchResult ra = solve(a, /*time_limit=*/0.0, /*seed=*/7, nullptr, nullptr, 3, nullptr,
                                  config, /*coord=*/nullptr);

    // A coordination object that is present but carries neither channel: the
    // guards inside the search must key on the CHANNELS, not on the pointer, or
    // ParallelSearch's own null-pool paths would diverge from this.
    SearchCoordination empty;
    Model b = quadratic_model();
    const SearchResult rb =
        solve(b, /*time_limit=*/0.0, /*seed=*/7, nullptr, nullptr, 3, nullptr, config, &empty);

    REQUIRE(ra.iterations == rb.iterations);
    REQUIRE(ra.feasible == rb.feasible);
    REQUIRE(ra.objective == rb.objective);
    REQUIRE(ra.termination == rb.termination);
    REQUIRE(ra.best_state.values == rb.best_state.values);
    REQUIRE(ra.perturbations == rb.perturbations);
}

// ---------------------------------------------------------------------------
// Submit when found
// ---------------------------------------------------------------------------

TEST_CASE("a solve submits every incumbent as it finds it", "[parallel][coord]") {
    // The point of the requirement is that sharing happens DURING the search,
    // not once at the end. One solve, one pool: if the pool holds more than one
    // solution when the call returns, they were submitted mid-run -- a
    // submit-at-the-end implementation can only ever put one there.
    SolutionPool pool(10);
    SearchCoordination coord;
    coord.pool = &pool;

    SearchConfig config;
    config.max_iterations = 50000;

    Model m = quadratic_model();
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/11, nullptr, nullptr, 3, nullptr, config, &coord);

    REQUIRE(r.feasible);
    REQUIRE(pool.size() > 1);
    auto best = pool.best();
    if (!best.has_value()) {
        FAIL("pool empty after a feasible solve");
        return;
    }
    REQUIRE(best->feasible);
    // The pool's best is the run's best: the last thing record_best shared was
    // the incumbent the run goes on to return.
    REQUIRE(best->objective == r.objective);
}

// ---------------------------------------------------------------------------
// Restart from the shared pool
// ---------------------------------------------------------------------------

TEST_CASE("a stalled search adopts a peer's solution from the pool", "[parallel][coord]") {
    skip_unless_libstdcxx_rng();
    // The model is chosen so the gift is genuinely OUT OF REACH of the search
    // itself inside the budget. `sum(x) >= kTarget` over kVars integer columns,
    // minimising sum of squares: reaching the target is easy and FJ does it in
    // one batch, but the OPTIMUM is the balanced assignment, and getting there
    // means moving mass between columns one jump at a time. A run that starts
    // by piling the target onto a few columns spends a long way climbing down.
    //
    // The control arm below is not decoration: without it this test passes
    // whether or not adoption works once the search reaches the gift alone.
    //
    // The size keeps the gift out of reach. At 20 columns the control reached
    // the gift's 180 after kicks started from the incumbent (#158); at 80 it
    // converged to 734 against the optimum's 720 until apply_jump stopped
    // declaring false local minima (#206). At 96 the control gets 876 against
    // the optimum's 864. If it goes vacuous again, raise the column count, not
    // the budget: the control's value is where the search CONVERGES here, not
    // where the budget stops it, so a longer run does not widen the margin.
    // (Scanned at #206: 112-176 columns also keep the control out of reach,
    // but flip the parity-dependent latch asserted below.)
    constexpr int kVars = 96;
    constexpr double kTarget = 3.0 * kVars;
    auto build = []() {
        Model m;
        std::vector<int32_t> xs;
        std::vector<int32_t> squares;
        auto two = m.constant(2);
        auto neg1 = m.constant(-1.0);
        xs.reserve(kVars);
        for (int i = 0; i < kVars; ++i) {
            xs.push_back(m.int_var(0, 10));
            squares.push_back(m.pow_expr(xs.back(), two));
        }
        std::vector<int32_t> row;
        row.push_back(m.constant(kTarget));
        for (int32_t x : xs) {
            row.push_back(m.prod(neg1, x));
        }
        m.add_constraint(m.sum(row));  // kTarget - sum(x) <= 0
        m.minimize(m.sum(squares));
        m.close();
        return m;
    };

    // The balanced assignment: every column at 3 -- sum kTarget, objective
    // 9 * kVars, which is this model's optimum.
    Model donor = build();
    Model::State balanced = donor.copy_state();
    for (int i = 0; i < kVars; ++i) {
        balanced.values[i] = 3.0;
    }
    constexpr double kGiftObjective = 9.0 * kVars;

    SearchConfig config;
    config.max_iterations = 20000;
    // Small batches so the run gets several of them, and a short
    // stagnation window so the full-period kick -- the only route adoption is
    // wired to -- is actually reached inside that many. Leaving
    // perturbation_period at its default of 100 would end the run before a
    // single kick, and shrinking max_iterations instead hits the OTHER cap in
    // budget_exhausted (`batches >= max_iterations`), which with the
    // unproductive exit ending batches early makes the batch count the binding
    // one and the run far longer than the iteration number suggests.
    config.batch_iterations = 100;
    config.perturbation_period = 2;

    // Control arm: same model, same seed, same budget, NO pool.
    Model control = build();
    const SearchResult rc = solve(control, /*time_limit=*/0.0, /*seed=*/3, nullptr, nullptr, 3,
                                  nullptr, config, /*coord=*/nullptr);
    REQUIRE(rc.feasible);
    // If this ever stops holding the test below has gone vacuous, and this is
    // the assertion that says so instead of quietly passing.
    INFO("control objective " << rc.objective << " must be worse than the gift's "
                              << kGiftObjective);
    REQUIRE(rc.objective > kGiftObjective);

    // Treatment arm. Capacity ONE, deliberately: the search shares its own
    // incumbents into this same pool, and get_restart_point draws from the
    // better half rather than the best, so with room for ten the draw would
    // usually be one of the search's own. At capacity one the pool keeps only
    // the best solution submitted -- the gift, since nothing this run finds
    // beats it -- and the draw is deterministic.
    Solution gift;
    gift.state = balanced;
    gift.objective = kGiftObjective;
    gift.feasible = true;
    SolutionPool pool(1);
    pool.submit(gift);

    SearchCoordination coord;
    coord.pool = &pool;
    // Adoption in isolation. With the shared bound on, the gift's objective
    // tightens the bound from the first batch (#179), which moves the whole
    // trajectory and with it the parity-dependent probe latch asserted below;
    // that mechanism has its own tests further down.
    coord.share_objective_bound = false;

    Model m = build();
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/3, nullptr, nullptr, 3, nullptr, config, &coord);

    REQUIRE(r.feasible);
    // Having been handed the gift, the run must not come back worse than it.
    INFO("pooled objective " << r.objective);
    REQUIRE(r.objective <= kGiftObjective + 1e-6);

    // A self-draw must NOT count as a kick. The capacity-1 pool holds nothing
    // but the gift, so a later full-period kick can only draw that -- and when
    // it does, holds_assignment stands the draw down and the kick falls through
    // to diversify(), which leaves the Float escape probe that maybe_diversify
    // just armed in place, whereas an adoption disarms it. So the latch sampled
    // at exit distinguishes "the last full-period kick was a stood-down
    // self-draw" from "it was an adoption".
    //
    // The worker is NOT reliably sitting on the gift when that test runs
    // (#158): diversify() restores kick_origin() -- the gift, which IS
    // best_state_ because it improved on the control's value -- and perturb()
    // moves at least one variable (#109/#111). So a self-draw depends on FJ
    // having come back to the gift: the parity dependence described below.
    // Re-measured at kVars = 80 after #158 and at kVars = 96 for #206: both
    // assertions hold. (The pre-#158 "armed with the guard, unarmed without
    // it" was measured at kVars = 20 on a replaced trajectory.)
    //
    // The control is asserted too, and that is the point of asserting it: this
    // proxy is parity-dependent -- it really says "the LAST full-period kick of
    // this run was a self-draw" -- so an engine change that shifts the batch
    // count by one could flip it. With both arms pinned, such a drift shows up
    // as "the control changed as well", which points at the model or the
    // budget, rather than as a bare red pointing at the guard.
    REQUIRE(rc.escape_probe_armed);
    REQUIRE(r.escape_probe_armed);

    // Adoption re-grounds the DAG, the violation manager and FJ, so what comes
    // back must be a real assignment of this model and not a half-restored one.
    // Verify it independently rather than trusting the search's own bookkeeping.
    Model check = build();
    check.restore_state(r.best_state);
    full_evaluate(check);
    const VerifyResult v = verify_model(check);
    INFO("verify errors: " << v.errors.size());
    REQUIRE(v.ok);
}

TEST_CASE("a pool solution that does not fit the model is refused", "[parallel][coord]") {
    // The factory is caller-supplied and nothing makes it return the same model
    // twice. A state of the wrong width restored element-wise into the wrong
    // variables would be searched from in silence, so the guard refuses it --
    // and the run must simply carry on, not throw and not hang.
    Solution alien;
    alien.state.values = {1.0, 2.0, 3.0, 4.0, 5.0};  // wider than the 2-var model
    alien.state.elements.resize(5);
    alien.objective = -1e9;  // sorts first, so get_restart_point will draw it
    alien.feasible = true;

    SolutionPool pool(10);
    pool.submit(alien);

    // Same shape of budget as the adoption test above, and for the same
    // reason: the guard is only exercised on a batch that actually reaches the
    // full-period kick, so a run that never stagnates would pass this whether
    // or not the guard exists. Model::restore_state throws on a size mismatch,
    // so with the guard gone the REQUIRE_NOTHROW below is what fails.
    SearchConfig config;
    config.max_iterations = 20000;
    config.batch_iterations = 100;
    config.perturbation_period = 2;

    SearchCoordination coord;
    coord.pool = &pool;

    Model m = quadratic_model();
    SearchResult r;
    REQUIRE_NOTHROW(
        r = solve(m, /*time_limit=*/0.0, /*seed=*/5, nullptr, nullptr, 3, nullptr, config, &coord));
    REQUIRE(r.feasible);
    REQUIRE(r.best_state.values.size() == 2);
    // The bogus objective never became the run's answer.
    REQUIRE(r.objective > 0.0);
}

// ---------------------------------------------------------------------------
// The stop flag
// ---------------------------------------------------------------------------

TEST_CASE("a raised stop flag ends a search that still has budget", "[parallel][coord]") {
    std::atomic<bool> stop{true};
    SearchCoordination coord;
    coord.stop = &stop;

    SearchConfig config;
    // Large enough that a broken stop check runs for ~20s -- comfortably past
    // the 5s assertion below -- and no larger, so a regression fails in half a
    // minute rather than parking a test run for three.
    config.max_iterations = 10000000;

    Model m = quadratic_model();
    const auto t0 = std::chrono::steady_clock::now();
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/9, nullptr, nullptr, 3, nullptr, config, &coord);
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    REQUIRE(elapsed < 5.0);
    // Not TimeLimit: this run had no wall clock at all, and reporting one would
    // make `time_seconds` read as a budget that was never set.
    REQUIRE(r.termination == TerminationReason::Stopped);
}

// ---------------------------------------------------------------------------
TEST_CASE("a portfolio result describes the state it returns", "[parallel]") {
    // Everything on a SearchResult that is a statement ABOUT the returned point
    // has to be assembled with it. Pins `best_violation`: built from the pool
    // (state, objective, feasibility flag only), it stayed at its +inf default,
    // so a caller gating publication on the residual (benchmarks/mipfeas)
    // rejected every parallel row.
    ParallelSearch ps(4);
    const SearchResult r = ps.solve(quadratic_model, /*time_limit=*/0.5, /*seed=*/42);

    REQUIRE(r.feasible);
    REQUIRE(std::isfinite(r.best_violation));
    REQUIRE(r.best_violation <= SearchConfig{}.feasibility_tolerance);
}

TEST_CASE("a portfolio result counts the work its workers did", "[parallel]") {
    // The same defect one field over: counters left at zero describe a run that
    // perturbed nothing and repaired nothing, and an ablation reading them would
    // conclude the mechanisms are never used.
    auto factory = [] { return integer_model(); };

    ParallelSearch ps(4);
    ParallelConfig par_config;
    par_config.n_threads = 4;
    SearchConfig cfg;
    cfg.perturbation_period = 1;  // kick on every non-improving batch
    cfg.batch_iterations = 50;
    auto lns_factory = []() -> std::shared_ptr<LNS> { return std::make_shared<LNS>(0.3); };
    const SearchResult r =
        ps.solve(factory, /*time_limit=*/0.5, /*seed=*/42, cfg, /*hook_factory=*/nullptr,
                 lns_factory, /*callback=*/nullptr, par_config);

    REQUIRE(r.iterations > 0);
    REQUIRE(r.perturbations > 0);
}

// ParallelSearch: no idle workers, and a global stop
// ---------------------------------------------------------------------------

TEST_CASE("the portfolio stops every worker once one solves the model", "[parallel]") {
    // The factory hands the FIRST worker to call it a satisfiable model and
    // every other worker an unsatisfiable one of the same shape. (First to
    // call, not index 0: the factory runs on the worker threads.) That
    // asymmetry is what makes the test discriminate: give every worker the same
    // easy model and they all finish in milliseconds on their own, so the call
    // returns fast whether or not the stop flag exists.
    //
    // Here, one worker finds its feasible point at once and the question is
    // settled. The others are grinding a model with no feasible point at all
    // and have no budget reason to stop, so without the flag this call blocks
    // until the wall clock runs out.
    std::atomic<int> handed{0};
    auto factory = [&handed]() {
        const int which = handed.fetch_add(1);
        Model m;
        auto x = m.int_var(0, 100);
        auto y = m.int_var(0, 100);
        auto neg1 = m.constant(-1.0);
        // x + y >= 10 is trivially satisfiable; x + y >= 1000 is not, the
        // domains cap the sum at 200. Same shape either way, so the pool's
        // entries stay mutually restorable.
        auto rhs = m.constant(which == 0 ? 10.0 : 1000.0);
        m.add_constraint(m.sum({rhs, m.prod(neg1, x), m.prod(neg1, y)}));
        m.close();
        return m;
    };

    const double budget = 30.0;
    ParallelSearch ps(4);
    const auto t0 = std::chrono::steady_clock::now();
    const SearchResult r = ps.solve(factory, budget, 42);
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    REQUIRE(r.feasible);
    REQUIRE(r.termination == TerminationReason::Feasible);
    // Generous against a solve that takes milliseconds: this is a "did the
    // other three workers hear about it at all" detector, not a performance
    // floor. Without the stop flag it is `budget`.
    INFO("elapsed " << elapsed << "s of a " << budget << "s budget");
    REQUIRE(elapsed < budget / 3.0);
}

TEST_CASE("a worker out of iterations is restarted, not left idle", "[parallel]") {
    // Each solve() is capped at a few thousand iterations while the portfolio
    // holds a wall-clock budget. Without the restart loop every worker returns
    // almost immediately and the cores sit out the rest of the run; with it,
    // each worker keeps restarting until the clock stops, so the total
    // iteration count runs far past n_threads * max_iterations.
    constexpr int kThreads = 2;
    constexpr int64_t kCap = 2000;
    const double budget = 2.0;

    SearchConfig config;
    config.max_iterations = kCap;

    ParallelConfig pc;
    pc.n_threads = kThreads;

    ParallelSearch ps(kThreads);
    const auto t0 = std::chrono::steady_clock::now();
    const SearchResult r = ps.solve([]() { return quadratic_model(); }, budget, 42, config, nullptr,
                                    nullptr, nullptr, pc);
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    REQUIRE(r.feasible);
    // A single solve per worker could account for at most this many iterations
    // (plus up to batch_iterations-1 of overshoot each). Exceeding it several
    // times over is the restart loop, and nothing else.
    REQUIRE(r.iterations > int64_t{4} * kThreads * kCap);
    // And the budget was actually used rather than returned early.
    REQUIRE(elapsed > budget * 0.5);
}

TEST_CASE("an LNS-due kick stands adoption down entirely", "[parallel][coord]") {
    // The structural version of `lns_calls > 0` in tests/test_search.cpp: with
    // lns_interval = 1 every full-period kick is LNS-due, so `lns_kick_due()`
    // short-circuits and adopt_from_pool() is NEVER CALLED -- not even to draw
    // from the RNG. A run with a pool must therefore be bit-identical to one
    // without, which is a far stronger statement than "some LNS ran".
    //
    // Delete `lns_kick_due() ||` from maybe_diversify and the pooled run adopts
    // the gift instead: the assignment moves, the RNG advances, and every
    // REQUIRE below parts company with the control.
    SearchConfig config;
    config.max_iterations = 20000;
    config.batch_iterations = 100;
    config.perturbation_period = 2;
    config.lns_interval = 1;

    LNS lns_a(0.3);
    Model a = quadratic_model();
    const SearchResult ra =
        solve(a, /*time_limit=*/0.0, /*seed=*/13, nullptr, &lns_a, 1, nullptr, config,
              /*coord=*/nullptr);

    // A distinct, feasible, better-than-reachable point, so adoption WOULD
    // succeed on the first kick if it were ever consulted. Capacity 1 keeps it
    // there against the run's own submissions.
    Model donor = quadratic_model();
    Solution gift;
    gift.state = donor.copy_state();
    gift.state.values[0] = 0.5;
    gift.state.values[1] = 0.5;
    gift.objective = 0.5;
    gift.feasible = true;
    SolutionPool pool(1);
    pool.submit(gift);
    SearchCoordination coord;
    coord.pool = &pool;
    // Off, because the claim is bit-identity with the pool-less run: the shared
    // bound (#179) would tighten to the gift's objective at the first batch
    // boundary without adoption ever being consulted, which is a different
    // mechanism from the one this pins.
    coord.share_objective_bound = false;

    LNS lns_b(0.3);
    Model b = quadratic_model();
    const SearchResult rb =
        solve(b, /*time_limit=*/0.0, /*seed=*/13, nullptr, &lns_b, 1, nullptr, config, &coord);

    // The cadence was actually reached, or the rest of this proves nothing.
    REQUIRE(ra.lns_repairs > 0);
    REQUIRE(ra.lns_repairs == rb.lns_repairs);
    REQUIRE(ra.iterations == rb.iterations);
    REQUIRE(ra.objective == rb.objective);
    REQUIRE(ra.best_state.values == rb.best_state.values);
}

TEST_CASE("adoption judges feasibility against its own model", "[parallel][coord]") {
    // `Solution::feasible` describes whatever model the SUBMITTER searched, and
    // nothing makes two workers' models identical. This gift is the right SHAPE
    // -- so the size guard passes it through -- flagged feasible, with an
    // objective better than anything reachable, and it flatly violates this
    // model's `x + y >= 1`.
    //
    // Replace `real_feasible()` with `sol->feasible` in adopt_from_pool and the
    // run adopts it as an incumbent, best_state_ becomes the violating point,
    // and the independent verify below goes red on a result reporting
    // feasible = true.
    // The point has to be TEMPTING as well as infeasible, or the test is
    // vacuous: adoption only takes a drawn point as its incumbent when the
    // objective RECOMPUTED at that point improves on what the worker holds, and
    // Solution::objective is used for nothing but the pool's sort order. So
    // x = y = 0 -- objective 0, below the model's feasible optimum of 0.5, and
    // flatly violating x + y >= 1.
    Model donor = quadratic_model();
    Solution liar;
    liar.state = donor.copy_state();
    liar.state.values[0] = 0.0;
    liar.state.values[1] = 0.0;
    liar.objective = -1e9;  // sorts first, so get_restart_point draws it
    liar.feasible = true;   // ...and lies about it

    SolutionPool pool(1);
    pool.submit(liar);
    SearchCoordination coord;
    coord.pool = &pool;

    SearchConfig config;
    config.max_iterations = 20000;
    config.batch_iterations = 100;
    config.perturbation_period = 2;

    Model m = quadratic_model();
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/21, nullptr, nullptr, 3, nullptr, config, &coord);

    REQUIRE(r.feasible);
    // The lie never became the answer.
    REQUIRE(r.objective > 0.0);
    Model check = quadratic_model();
    check.restore_state(r.best_state);
    full_evaluate(check);
    const VerifyResult v = verify_model(check);
    INFO("verify errors: " << v.errors.size());
    REQUIRE(v.ok);
}

TEST_CASE("a worker that throws after sharing still propagates", "[parallel]") {
    // record_best() -- and with it share() -- runs BEFORE hook->solve(), so each
    // worker puts an incumbent in the pool and only then dies. The pool is
    // therefore NOT empty when the aggregation runs, and `pool.best()` alone can
    // no longer tell "every worker died" from "a worker succeeded". Drop the
    // all_failed test in src/pool.cpp back to a bare `if (!best)` and this
    // returns a dead worker's mid-run snapshot as a result instead of throwing.
    struct ThrowingHook : InnerSolverHook {
        void solve(Model& /*model*/, ViolationManager& /*vm*/,
                   const std::vector<int32_t>& /*last_changed_vars*/ = {},
                   StopRef /*stop*/ = {}) override {
            throw std::runtime_error("hook failed");
        }
    };
    auto hook_factory = [](Model&) -> std::shared_ptr<InnerSolverHook> {
        return std::make_shared<ThrowingHook>();
    };
    std::function<std::shared_ptr<LNS>()> no_lns;

    ParallelSearch ps(2);
    ParallelConfig pc;
    pc.n_threads = 2;
    REQUIRE_THROWS_MATCHES(ps.solve([]() { return quadratic_model(); }, 2.0, 42, SearchConfig{},
                                    hook_factory, no_lns, nullptr, pc),
                           std::runtime_error, Catch::Matchers::Message("hook failed"));
}

TEST_CASE("a stop flag raised mid-search ends the run where it stands", "[parallel][coord]") {
    // The other stop-flag test pre-raises the flag, so the loop condition is
    // false on its first evaluation and no batch ever runs. This covers the
    // case the mechanism actually exists for: cancellation at a batch boundary,
    // part-way through a search that is doing work.
    //
    // The flag is raised from inside the search's own progress callback rather
    // than from a sleeping thread, so the test is deterministic and carries no
    // wall-clock assertion (tests/CMakeLists.txt's #104 note asks for exactly
    // that restraint).
    struct StopOnProgress : SolveCallback {
        std::atomic<bool>* flag;
        int seen = 0;
        explicit StopOnProgress(std::atomic<bool>* f) : flag(f) {}
        void on_progress(const SolveProgress& /*p*/) override {
            if (++seen >= 2) {
                flag->store(true, std::memory_order_relaxed);
            }
        }
    };

    std::atomic<bool> stop{false};
    SearchCoordination coord;
    coord.stop = &stop;
    StopOnProgress cb(&stop);

    SearchConfig config;
    config.max_iterations = 10000000;  // would run far past the cancellation
    config.batch_iterations = 100;

    Model m = quadratic_model();
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/5, nullptr, nullptr, 3, &cb, config, &coord);

    REQUIRE(r.termination == TerminationReason::Stopped);
    // The distinguishing assertion: the run was cancelled MID-FLIGHT, not before
    // it started. Without it this passes on the pre-raised case too.
    REQUIRE(r.iterations > 0);
    REQUIRE(r.iterations < config.max_iterations);
}

TEST_CASE("a one-worker portfolio is still a correct portfolio", "[parallel]") {
    // n_threads == 1 is reachable from C++ and from Python (the CLI routes it to
    // the single-threaded path instead, so nothing else covers it). It is not
    // equivalent to a bare solve(): the lone worker's pool holds only its own
    // incumbents, so every adoption it makes is a self-restart. Whatever that
    // does to search quality, the result must still be a valid assignment.
    ParallelSearch ps(1);
    const SearchResult r = ps.solve([]() { return quadratic_model(); }, 1.0, 42);
    REQUIRE(r.feasible);

    Model check = quadratic_model();
    REQUIRE(r.best_state.values.size() == check.num_vars());
    check.restore_state(r.best_state);
    full_evaluate(check);
    REQUIRE(verify_model(check).ok);
}

TEST_CASE("SolutionPool clamps a degenerate capacity", "[pool]") {
    // A direct caller reaches this constructor unvalidated, so the clamp is the
    // guard. A capacity of 0 with no clamp makes submit() resize to 0 and best()
    // return nullopt on a pool that was just handed a solution. (A portfolio
    // never gets here with 0 -- effective_pool_capacity intercepts it first --
    // but SolutionPool is public API and this is its own contract.)
    SolutionPool pool(0);
    for (int i = 0; i < 3; ++i) {
        Solution s;
        s.objective = static_cast<double>(i);
        s.feasible = true;
        pool.submit(s);
    }
    REQUIRE(pool.size() == 1);
    auto best = pool.best();
    if (!best.has_value()) {
        FAIL("clamped pool dropped every solution");
        return;
    }
    REQUIRE(best->objective == 0.0);
    // And the read side's own clamp: a negative k is not a buffer underrun.
    REQUIRE(pool.top_k(-1).empty());
}

TEST_CASE("an iteration-only portfolio returns instead of restarting forever", "[parallel]") {
    // `time_limit <= 0` disables the wall clock, leaving SearchConfig::
    // max_iterations as the only budget -- a supported call shape, and the one
    // the removed epoch-sync mode used. The restart loop must NOT restart there:
    // there is no "time the predecessor left" to run on, so every restart would
    // hand the worker its whole iteration budget again, and the run hangs.
    //
    // The TIMEOUT on this test in tests/CMakeLists.txt is what makes the
    // regression report itself; without it a failure is an inconclusive
    // never-finishing run.
    SearchConfig config;
    config.max_iterations = 500;

    ParallelConfig pc;
    pc.n_threads = 2;

    ParallelSearch ps(2);
    SearchResult r;
    REQUIRE_NOTHROW(r = ps.solve([]() { return quadratic_model(); }, /*time_limit=*/0.0, 42, config,
                                 nullptr, nullptr, nullptr, pc));
    REQUIRE(r.feasible);
    // One solve per worker, so the iteration count is bounded by the budget each
    // was given (plus a batch of overshoot apiece). This is the assertion that
    // distinguishes "returned" from "restarted a few times and then returned".
    REQUIRE(r.iterations <= int64_t{2} * pc.n_threads * config.max_iterations);
    REQUIRE(r.termination == TerminationReason::IterationLimit);
}

// ---------------------------------------------------------------------------
// Worker seeding (#135 A3)
// ---------------------------------------------------------------------------

TEST_CASE("adjacent base seeds do not share worker streams", "[parallel][seed]") {
    // The summed `base + worker + restart * n_threads` scheme #135 replaced
    // was a bijection within one run, but at 12 workers `--seed 42` and
    // `--seed 43` shared 11 of their 12 base streams, so bumping the seed
    // barely changed the portfolio.
    constexpr int kWorkers = 12;
    std::set<uint64_t> a;
    std::set<uint64_t> b;
    for (int w = 0; w < kWorkers; ++w) {
        a.insert(portfolio_worker_seed(42, w, 0));
        b.insert(portfolio_worker_seed(43, w, 0));
    }
    REQUIRE(a.size() == kWorkers);  // no collisions within a run
    REQUIRE(b.size() == kWorkers);
    std::vector<uint64_t> shared;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(shared));
    INFO("shared streams between seed 42 and 43: " << shared.size());
    REQUIRE(shared.empty());
}

TEST_CASE("worker seeds are distinct across workers and restarts", "[parallel][seed]") {
    // Within one run the scheme must still be injective over (worker, restart),
    // which is what stops a restart replaying the run that just stalled. This
    // is the property the old scheme had and the new one must not lose.
    std::set<uint64_t> seen;
    int count = 0;
    for (int w = 0; w < 32; ++w) {
        for (int r = 0; r < 32; ++r) {
            seen.insert(portfolio_worker_seed(7, w, r));
            ++count;
        }
    }
    REQUIRE(static_cast<int>(seen.size()) == count);
    // ...and it is a pure function, or a restart would not be reproducible at
    // all for a fixed seed on a fixed schedule.
    REQUIRE(portfolio_worker_seed(7, 3, 5) == portfolio_worker_seed(7, 3, 5));
}

// ---------------------------------------------------------------------------
// Worker variants (#474)
// ---------------------------------------------------------------------------

TEST_CASE("worker variants give seven distinct configs and leave worker 0 alone",
          "[parallel][diversify]") {
    // The knobs the table touches, as one comparable value.
    const auto knobs = [](const SearchConfig& c) {
        return std::make_tuple(c.novelty_jump_probability, c.perturbation_period,
                               c.perturbation_probability, c.fpr_batch_probability,
                               c.lns_repair_fpr, c.lns_interval, c.fj_objective_tie_break);
    };
    const SearchConfig base;
    std::set<decltype(knobs(base))> seen = {knobs(base)};
    for (int w = 1; w < 8; ++w) {
        SearchConfig c = base;
        apply_worker_variant(c, w);
        INFO("worker " << w);
        REQUIRE(seen.insert(knobs(c)).second);
    }
    for (const int w : {0, 8, 16}) {
        SearchConfig c = base;
        apply_worker_variant(c, w);
        REQUIRE(knobs(c) == knobs(base));
    }
    // Worker 5 raises a typed FPR probability's floor, never lowers it.
    SearchConfig high = base;
    high.fpr_batch_probability = 0.5;
    apply_worker_variant(high, 5);
    REQUIRE(high.fpr_batch_probability == 0.5);
    REQUIRE(high.lns_repair_fpr);
}

namespace {

// The objective of the worker's first new best: on the model below, its start.
class FirstBest : public Tracer {
public:
    explicit FirstBest(double& out) : out_(out) {}
    void new_best(double objective, double /*seconds*/) override {
        if (std::isnan(out_)) {
            out_ = objective;
        }
    }

private:
    double& out_;
};

// min x^2 + y^2 over [-5, 5]^2 under a constraint that never binds: FJ's
// closest-to-zero start (0, 0) is feasible and optimal, so a first best above
// 0 is a jittered start.
Model jitter_probe_model() {
    Model m;
    const int32_t x = m.float_var(-5, 5);
    const int32_t y = m.float_var(-5, 5);
    const int32_t two = m.constant(2.0);
    m.add_constraint(m.leq(m.sum({x, y}), m.constant(20.0)));
    m.minimize(m.sum({m.pow_expr(x, two), m.pow_expr(y, two)}));
    m.close();
    return m;
}

}  // namespace

TEST_CASE("a portfolio jitters the Float start on odd workers only", "[parallel][jitter]") {
    // Bound sharing off, so worker 0's optimum cannot reach a peer before its
    // first feasible point; each tracer writes only its own worker's slot.
    constexpr int kThreads = 4;
    std::array<double, kThreads> first{};
    first.fill(std::numeric_limits<double>::quiet_NaN());
    SearchConfig config;
    config.max_iterations = 50;
    config.batch_iterations = 10;
    config.float_start_jitter = 0.5;
    ParallelConfig pc;
    pc.n_threads = kThreads;
    pc.share_objective_bound = false;
    pc.tracer_factory = [&first](int worker) -> std::unique_ptr<Tracer> {
        return std::make_unique<FirstBest>(first[static_cast<size_t>(worker)]);
    };
    ParallelSearch ps(kThreads);
    const SearchResult r = ps.solve(jitter_probe_model, /*time_limit=*/0.0, /*seed=*/42, config,
                                    /*hook_factory=*/nullptr, /*lns_factory=*/nullptr,
                                    /*callback=*/nullptr, pc);
    REQUIRE(r.feasible);
    for (int w = 0; w < kThreads; ++w) {
        const double obj = first[static_cast<size_t>(w)];
        CAPTURE(w, obj);
        REQUIRE_FALSE(std::isnan(obj));
        if (w % 2 == 0) {
            REQUIRE(obj == 0.0);
        } else {
            REQUIRE(obj > 0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// A worker that throws is not abandoned (#135 A1)
// ---------------------------------------------------------------------------

namespace {

// Throws on its first `fail_times` invocations, then behaves. Models a
// transient failure inside the search -- a bad_alloc under memory pressure --
// as against a factory that cannot build its model at all.
struct FlakyHook : InnerSolverHook {
    explicit FlakyHook(int fail_times) : remaining_failures(fail_times) {}
    void solve(Model& /*model*/, ViolationManager& /*vm*/,
               const std::vector<int32_t>& /*last_changed_vars*/ = {},
               StopRef /*stop*/ = {}) override {
        if (remaining_failures > 0) {
            --remaining_failures;
            throw std::runtime_error("transient hook failure");
        }
        ++successes;
    }
    int remaining_failures;
    int successes = 0;
};

}  // namespace

TEST_CASE("a worker whose search throws is restarted, not abandoned", "[parallel]") {
    // A throw restarts the worker rather than exiting its thread, which would
    // leave its core idle for the rest of the run. Remove the retry (break
    // instead of continue in run_worker's catch) and this goes red: no hook
    // ever gets past its failures, so `successes` stays 0 and the run is not
    // feasible.
    std::atomic<int> total_successes{0};
    auto hook_factory = [&total_successes](Model&) -> std::shared_ptr<InnerSolverHook> {
        // One failure per worker, then fine.
        struct Reporting : FlakyHook {
            explicit Reporting(std::atomic<int>& sink) : FlakyHook(1), out(sink) {}
            ~Reporting() override { out.fetch_add(successes); }
            std::atomic<int>& out;
        };
        return std::make_shared<Reporting>(total_successes);
    };
    std::function<std::shared_ptr<LNS>()> no_lns;

    ParallelSearch ps(2);
    ParallelConfig pc;
    pc.n_threads = 2;
    SearchResult r;
    REQUIRE_NOTHROW(r = ps.solve([]() { return quadratic_model(); }, 2.0, 42, SearchConfig{},
                                 hook_factory, no_lns, nullptr, pc));
    REQUIRE(r.feasible);
    // The workers got past their failures and kept working, rather than dying
    // on the first throw.
    REQUIRE(total_successes.load() > 0);
}

TEST_CASE("a completed attempt resets a worker's consecutive-failure count", "[parallel]") {
    // run_worker gives up after kMaxWorkerRetries (3) CONSECUTIVE throws; a
    // solve that returns normally resets the count. The sequence here is
    // throw, throw, completed attempt(s), throw: with the reset that last throw
    // is failure 1 of a fresh run and the worker restarts; without it
    // (`consecutive_failures = 0;` deleted) it is failure 3 and the worker stops
    // for good, so the hook is never called again. Red-checked: with that line
    // deleted this fails on `calls > kLateThrowCall + 1` (54 > 54).
    //
    // No clock decides where the late throw lands. An attempt is capped at
    // kCap batches (SearchConfig::max_iterations also bounds batches, and the
    // loop checks it before each one) and the hook runs at most once per batch
    // -- only on a feasible one -- so kCap + 1 uneventful hook calls after the
    // second throw cannot all belong to one attempt: at least one attempt ended
    // between them. The only other ways an attempt ends are this hook throwing
    // (it does not, in that window) and the deadline, after which nothing runs.
    constexpr int kCap = 50;
    constexpr int kEarlyThrows = 2;
    constexpr int kLateThrowCall = kEarlyThrows + kCap + 1;

    struct Scripted : InnerSolverHook {
        void solve(Model& /*model*/, ViolationManager& /*vm*/,
                   const std::vector<int32_t>& /*last_changed_vars*/ = {},
                   StopRef /*stop*/ = {}) override {
            const int call = calls++;
            if (call < kEarlyThrows || call == kLateThrowCall) {
                late_thrown = late_thrown || call == kLateThrowCall;
                throw std::runtime_error("scripted hook failure");
            }
        }
        int calls = 0;
        bool late_thrown = false;
    };
    // Built on the worker thread and read here only after solve() has joined it.
    std::shared_ptr<Scripted> hook;
    auto hook_factory = [&hook](Model&) -> std::shared_ptr<InnerSolverHook> {
        hook = std::make_shared<Scripted>();
        return hook;
    };
    std::function<std::shared_ptr<LNS>()> no_lns;

    SearchConfig config;
    config.max_iterations = kCap;
    ParallelConfig pc;
    pc.n_threads = 1;
    ParallelSearch ps(1);
    // A model with an objective, so no attempt ends Feasible and stops the run.
    // The wall clock only has to outlast the scripted sequence -- kLateThrowCall
    // + 2 hook calls, each on a batch of a two-variable model -- and the run uses
    // all of it, so it is kept short.
    SearchResult r;
    REQUIRE_NOTHROW(r = ps.solve([]() { return quadratic_model(); }, 1.0, 42, config, hook_factory,
                                 no_lns, nullptr, pc));
    if (hook == nullptr) {
        FAIL("the hook factory was never called");
        return;
    }
    REQUIRE(hook->late_thrown);
    // The worker restarted after the late throw instead of giving up.
    REQUIRE(hook->calls > kLateThrowCall + 1);
    REQUIRE(r.feasible);
}

// ---------------------------------------------------------------------------
// The objective bound after adoption (#135 A2, B3)
// ---------------------------------------------------------------------------

namespace {

// Reads the model's objective bound every time the search polishes a feasible
// point. The hook is the only extension point handed the Model itself, so it is
// the one place a test can watch a value the SearchResult does not carry.
struct BoundWatcher : InnerSolverHook {
    void solve(Model& model, ViolationManager& /*vm*/,
               const std::vector<int32_t>& /*last_changed_vars*/ = {},
               StopRef /*stop*/ = {}) override {
        bounds.push_back(model.objective_bound());
    }
    std::vector<double> bounds;
};

}  // namespace

TEST_CASE("adopting a worse point does not relax objective pressure", "[parallel][coord]") {
    // record_best rewrites the bound ONLY on a strict improvement over
    // best_feasible_obj_, so a bound loosened by an adoption can never tighten
    // back: the worker searches with the artificial `obj <= bound` row satisfied
    // and no objective signal until it beats its own all-time best. Adoption
    // therefore derives the bound from the TIGHTER of the adopted point and its
    // own incumbent. Delete the `std::min` against best_feasible_obj_ and the
    // observed bound sequence stops being monotone, which is what this asserts.
    //
    // No planted gift: a pool seeded with a deliberately WORSE solution is the
    // wrong setup, because `submit` sorts best-first and trims, so the plant is
    // evicted by the worker's own first incumbent and never drawn. The loosening
    // case arises on its own -- the worker fills the pool with its own improving
    // trajectory, and `get_restart_point` draws from the better HALF, which is
    // its best five, four of which are older and worse than its current best.
    //
    // The model keeps producing new incumbents for a long time, which is what
    // fills a pool with distinct entries.
    SolutionPool pool(10);
    SearchCoordination coord;
    coord.pool = &pool;

    SearchConfig config;
    config.max_iterations = 20000;
    config.batch_iterations = 100;
    config.perturbation_period = 2;

    BoundWatcher watcher;
    Model m = integer_model();
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/17, &watcher, nullptr, 3, nullptr, config, &coord);

    REQUIRE(r.feasible);
    // The run reached the code path at all: many feasible points polished, and a
    // full pool of its own incumbents to draw worse ones from.
    REQUIRE(watcher.bounds.size() > 5);
    REQUIRE(pool.size() > 1);
    // Monotone non-increasing over every finite bound observed. A loosening
    // adoption shows up here as a step back up.
    double previous = std::numeric_limits<double>::infinity();
    for (double b : watcher.bounds) {
        if (!std::isfinite(b)) {
            continue;  // the pre-incumbent sentinel; see record_best
        }
        INFO("bound went from " << previous << " to " << b);
        REQUIRE(b <= previous + 1e-9);
        previous = b;
    }
}

TEST_CASE("drawing an infeasible pool entry is safe", "[parallel][coord]") {
    // The pool holds infeasible entries: `solve_portfolio` submits each worker's
    // closest approach at the end of a run that never reached feasibility, so a
    // peer can draw one. This pins that doing so is safe -- the adoption
    // re-grounds the DAG, leaves no NaN in the violation machinery, and the run
    // still terminates with a diagnosable result.
    //
    // The model has NO feasible point (x, y in [0, 1] cannot sum to 5), which is
    // what makes the plant reachable at all: `share()` is only called from
    // `record_best`, so a run that never becomes feasible never submits, and the
    // plant is never outranked (on a solvable model feasible submits outrank
    // it, and with a capacity-1 pool the first one evicted it before any
    // draw). `submit` sorts feasible-first, so
    // an infeasible entry sorts LAST and the better-half draw can only ever
    // reach it when the pool is entirely infeasible.
    //
    // What this does NOT claim: that the `feasible_here` guard on the bound
    // derivation changes an outcome. It does not have a distinct behavioural
    // observable -- `max_real_violation` excludes the artificial objective row,
    // so even an unmeetable bound leaves feasibility reporting unchanged. The
    // guard is argued from record_best's invariant, not measured.
    auto build = []() {
        Model m;
        auto x = m.float_var(0, 1);
        auto y = m.float_var(0, 1);
        auto neg1 = m.constant(-1.0);
        auto two = m.constant(2);
        m.add_constraint(m.sum({m.constant(5.0), m.prod(neg1, x), m.prod(neg1, y)}));
        m.minimize(m.sum({m.pow_expr(x, two), m.pow_expr(y, two)}));
        m.close();
        return m;
    };

    Model donor = build();
    Solution approach;
    approach.state = donor.copy_state();
    approach.state.values[0] = 1.0;
    approach.state.values[1] = 1.0;  // the closest approach: violation 3
    approach.objective = 2.0;
    approach.feasible = false;  // honestly flagged, as solve_portfolio submits it

    SolutionPool pool(10);
    pool.submit(approach);
    SearchCoordination coord;
    coord.pool = &pool;

    SearchConfig config;
    config.max_iterations = 5000;
    config.batch_iterations = 100;
    config.perturbation_period = 2;

    Model m = build();
    SearchResult r;
    REQUIRE_NOTHROW(r = solve(m, /*time_limit=*/0.0, /*seed=*/23, nullptr, nullptr, 3, nullptr,
                              config, &coord));

    REQUIRE_FALSE(r.feasible);
    // The diagnosable part: a NaN anywhere in the bound or the re-grounding
    // poisons the violation machinery, and this is where it would surface.
    REQUIRE(std::isfinite(r.best_violation));
    REQUIRE(r.best_violation > 0.0);
    // ...and the state handed back is still a state of this model.
    REQUIRE(r.best_state.values.size() == m.num_vars());
    // The plant survived to be drawable, which is what makes the above non-vacuous.
    REQUIRE(pool.size() == 1);
}

TEST_CASE("the portfolio pool capacity scales with the worker count", "[parallel]") {
    // The auto rule behind ParallelConfig::pool_capacity = 0. A pool smaller
    // than the worker count cannot represent the portfolio at all: `submit`
    // sorts globally and applies no per-worker quota, so at 32 workers a
    // capacity of 10 holds the ten best objectives and nothing else.
    //
    // Replace effective_pool_capacity's body with `return requested;` and every
    // portfolio pool falls back to SolutionPool's own max(1, ...) clamp, i.e.
    // capacity 1 -- which still produces feasible, verifiable results, so only a
    // direct test of the rule catches it.
    REQUIRE(effective_pool_capacity(0, 32) == 64);
    REQUIRE(effective_pool_capacity(0, 12) == 24);
    // Floored at 10, so a small portfolio is not handed a pool too small to hold
    // a useful spread.
    REQUIRE(effective_pool_capacity(0, 1) == 10);
    REQUIRE(effective_pool_capacity(0, 4) == 10);
    // An explicit request wins, however small.
    REQUIRE(effective_pool_capacity(7, 32) == 7);
    REQUIRE(effective_pool_capacity(1, 32) == 1);
    // Negative is a caller error and folds into auto rather than silently
    // becoming a one-solution pool.
    REQUIRE(effective_pool_capacity(-1, 12) == 24);
}

// ---------------------------------------------------------------------------
// TerminationReason::Stopped, end to end (#135 B)
// ---------------------------------------------------------------------------

TEST_CASE("every TerminationReason has a distinct stable token", "[parallel][search]") {
    // The tokens are the JSONL `termination` field, so they are a machine
    // contract, and `Stopped` was added to the enum by the cooperative
    // portfolio. A missing `case` is a -Wswitch warning rather than a test
    // failure, and a token that silently duplicated another would not even be
    // that.
    const std::vector<TerminationReason> all = {
        TerminationReason::TimeLimit, TerminationReason::IterationLimit,
        TerminationReason::Feasible,  TerminationReason::NoBudget,
        TerminationReason::Stopped,   TerminationReason::Cancelled,
    };
    std::set<std::string> tokens;
    for (TerminationReason t : all) {
        const char* name = termination_reason_name(t);
        REQUIRE(name != nullptr);
        REQUIRE(std::string(name) != "unknown");
        tokens.insert(name);
    }
    REQUIRE(tokens.size() == all.size());
    REQUIRE(std::string(termination_reason_name(TerminationReason::Stopped)) == "stopped");
    REQUIRE(std::string(termination_reason_name(TerminationReason::Cancelled)) == "cancelled");
}

// ---------------------------------------------------------------------------
// ParallelConfig::pool_capacity actually reaches the pool (#135 B)
// ---------------------------------------------------------------------------

TEST_CASE("pool_capacity reaches the pool the workers share", "[parallel]") {
    // Pins that the field reaches the SolutionPool constructor: without this,
    // deleting the parameter from solve_portfolio leaves the whole suite green.
    //
    // One worker and an iteration-only budget make the run fully deterministic
    // (no wall clock, and the no-deadline break means exactly one solve), so the
    // only thing separating the two arms is how many solutions the pool keeps --
    // which changes what get_restart_point can draw, and so the trajectory.
    SearchConfig config;
    config.max_iterations = 20000;
    config.batch_iterations = 100;
    config.perturbation_period = 2;

    auto run = [&config](int capacity) {
        ParallelConfig pc;
        pc.n_threads = 1;
        pc.pool_capacity = capacity;
        ParallelSearch ps(1);
        return ps.solve([]() { return integer_model(); }, /*time_limit=*/0.0, /*seed=*/31, config,
                        nullptr, nullptr, nullptr, pc);
    };

    const SearchResult tight = run(1);
    const SearchResult loose = run(10);

    REQUIRE(tight.feasible);
    REQUIRE(loose.feasible);
    // Same seed, same budget, same model, one worker: if the capacity never
    // reached the pool these two runs would be bit-identical.
    //
    // The assertion is on ITERATIONS, not on the objective or the state: both
    // arms converge to this model's optimum, so those agree while the
    // trajectories differ. The iteration count is where the difference shows --
    // measured 20 029 against 20 038 -- and it is exact, because the run is
    // fully deterministic (see the top of this test).
    INFO("capacity 1 -> " << tight.iterations << " iterations, capacity 10 -> "
                          << loose.iterations);
    REQUIRE(tight.iterations != loose.iterations);
}

TEST_CASE("the portfolio returns a verifiable assignment", "[parallel]") {
    // The returned state can come from a DIFFERENT worker's model than the one
    // that recorded it last, so "is this a valid assignment of the model" is
    // not implied by the single-solve tests. Check it independently.
    ParallelSearch ps(4);
    const SearchResult r = ps.solve([]() { return quadratic_model(); }, 1.0, 42);
    REQUIRE(r.feasible);

    Model check = quadratic_model();
    REQUIRE(r.best_state.values.size() == check.num_vars());
    check.restore_state(r.best_state);
    full_evaluate(check);
    const VerifyResult v = verify_model(check);
    INFO("verify errors: " << v.errors.size());
    REQUIRE(v.ok);
}

// ---------------------------------------------------------------------------
// Move generators are per worker (#165)
// ---------------------------------------------------------------------------

namespace {

/// Records, through a mutex-guarded registry, every clone this prototype
/// produced and how many commits each of those clones saw.
///
/// The counter that matters is `own_commits_`, which is per INSTANCE: if the
/// portfolio handed every worker the same generator object, the prototype's own
/// counter would move and the per-clone counts would not add up. A generator is
/// free to hold exactly this kind of state -- a cache, a cursor, a counter --
/// which is why cloning rather than sharing is the contract.
struct CloneRegistry {
    std::mutex mu;
    /// Identity TOKENS, not generator addresses. A clone dies when its worker
    /// restarts, and the allocator hands the very same address straight back to
    /// the next clone on that thread -- so comparing raw `this` pointers reports
    /// a duplicate for a perfectly correct restart, and whether it does depends
    /// on whether the budget produced one. The registry keeps each token alive,
    /// which is what makes its address unique for the whole run.
    std::vector<std::shared_ptr<const int>> identities;
    std::vector<int> per_clone_commits;
    int total_commits = 0;
};

class CountingGenerator final : public MoveGenerator {
public:
    CountingGenerator(int32_t var_id, std::shared_ptr<CloneRegistry> registry)
        : var_id_(var_id),
          registry_(std::move(registry)),
          identity_(std::make_shared<const int>(0)) {}

    // The slot is allocated in clone(), so the destructor only stores.
    ~CountingGenerator() override {
        if (registered_) {
            const std::scoped_lock lock(registry_->mu);
            registry_->per_clone_commits[slot_] = own_commits_;
        }
    }
    CountingGenerator(const CountingGenerator&) = delete;
    CountingGenerator& operator=(const CountingGenerator&) = delete;
    CountingGenerator(CountingGenerator&&) = delete;
    CountingGenerator& operator=(CountingGenerator&&) = delete;

    [[nodiscard]] std::string_view name() const override { return "counting"; }
    [[nodiscard]] ConstSpan<int32_t> scope() const override { return {&var_id_, 1}; }

    void generate(MoveContext& ctx, std::vector<Move>& out) override {
        generate_standard_moves(ctx.model.var(var_id_), ctx.rng, out, nullptr);
    }

    void on_commit(const Move& /*move*/) override {
        ++own_commits_;
        const std::scoped_lock lock(registry_->mu);
        ++registry_->total_commits;
    }

    [[nodiscard]] int own_commits() const { return own_commits_; }

    [[nodiscard]] std::unique_ptr<MoveGenerator> clone() const override {
        auto copy = std::make_unique<CountingGenerator>(var_id_, registry_);
        const std::scoped_lock lock(registry_->mu);
        registry_->identities.push_back(copy->identity_);
        copy->slot_ = registry_->per_clone_commits.size();
        registry_->per_clone_commits.push_back(0);
        copy->registered_ = true;
        return copy;
    }

private:
    int32_t var_id_;
    std::shared_ptr<CloneRegistry> registry_;
    std::shared_ptr<const int> identity_;
    int own_commits_ = 0;
    size_t slot_ = 0;
    bool registered_ = false;  // only a clone publishes its count on destruction
};

Model set_cover_toy() {
    Model m;
    Expr chosen = m.Set(12, 1, 6, "chosen");
    for (int r = 0; r < 4; ++r) {
        const int base = r;
        Expr covered(
            &m, m.lambda_sum(chosen.handle, [base](int e) { return (e % 4 == base) ? 1.0 : 0.0; }));
        m.add_constraint(covered >= m.Constant(1.0));
    }
    m.minimize(m.lambda_sum(chosen.handle, [](int e) { return 1.0 + (0.1 * e); }));
    m.close();
    return m;
}

}  // namespace

TEST_CASE("each portfolio worker gets its own move generator", "[parallel][structural]") {
    // A generator registered on SearchConfig is SHARED by every worker's config
    // copy -- `SearchConfig cfg = ctx.config` copies a vector of shared_ptr, not
    // the generators. What keeps that from being a data race is that each
    // worker's StructuralBatch clones what it was given, so the registered
    // instance is never touched by the search.
    auto registry = std::make_shared<CloneRegistry>();
    Model master = set_cover_toy();
    const int32_t set_var = 0;
    auto prototype = std::make_shared<CountingGenerator>(set_var, registry);

    SearchConfig cfg;
    cfg.default_structural_generators = false;  // only ours, so the counts are ours
    cfg.structural_batch_probability = 1.0;
    cfg.batch_iterations = 50;
    cfg.move_generators.push_back(prototype);

    constexpr int kThreads = 4;
    ParallelSearch ps(kThreads);
    ParallelConfig par_config;
    par_config.n_threads = kThreads;
    const SearchResult r =
        ps.solve(master, /*time_limit=*/0.5, /*seed=*/42, cfg, /*hook_factory=*/nullptr,
                 /*lns_factory=*/nullptr, /*callback=*/nullptr, par_config);
    REQUIRE(r.iterations >= 0);

    const std::scoped_lock lock(registry->mu);
    // One clone per worker at least (a restarted worker builds another).
    REQUIRE(registry->identities.size() >= static_cast<size_t>(kThreads));
    std::set<const void*> distinct;
    for (const std::shared_ptr<const int>& token : registry->identities) {
        distinct.insert(token.get());
    }
    REQUIRE(distinct.size() == registry->identities.size());
    // The instance the caller registered was never run, so its own state is
    // untouched -- the property that makes sharing the registration safe.
    REQUIRE(prototype->own_commits() == 0);
    // Every commit was attributed to exactly one clone: none lost, none double
    // counted, which is what a shared mutable generator would break.
    REQUIRE(registry->total_commits > 0);
    int summed = 0;
    for (int c : registry->per_clone_commits) {
        summed += c;
    }
    REQUIRE(summed == registry->total_commits);
}

// ---------------------------------------------------------------------------
// Worker accounting (#170)
// ---------------------------------------------------------------------------
//
// A worker that dies is absorbed -- the survivors' result is returned -- so the
// result has to SAY how many ran, or a benchmark row claims every thread it asked
// for. Failures are injected through `ParallelConfig::tracer_factory`, which is
// handed the worker's index: a tracer that throws from `batch_end` raises inside
// that one worker's `solve()`, on its own thread, deterministically and through
// public API only -- no test seam in src/.

namespace {

// Throws `std::bad_alloc` -- the failure a memory cap produces -- from every
// `batch_end` after the first `spared` ones.
struct AllocFailingTracer : Tracer {
    explicit AllocFailingTracer(int spared) : spared_batches(spared) {}
    void batch_end(BatchKind /*kind*/, int64_t /*iterations*/, bool /*improved*/) override {
        if (++batches > spared_batches) {
            throw std::bad_alloc();
        }
    }
    int spared_batches;
    int batches = 0;
};

// A tracer factory that fails worker `victim` after `spared` batches and leaves
// every other worker untraced.
std::function<std::unique_ptr<Tracer>(int)> fail_worker(int victim, int spared) {
    return [victim, spared](int worker) -> std::unique_ptr<Tracer> {
        if (worker != victim) {
            return nullptr;
        }
        return std::make_unique<AllocFailingTracer>(spared);
    };
}

// Throws `std::bad_alloc` from the first `batch_end` of the worker's SECOND
// attempt, and from every one after it. `iterations` is the attempt's own
// cumulative count and each attempt starts it again from zero, so the first
// value that is LOWER than its predecessor opens a new attempt: the first
// attempt returned normally, and the worker dies on its restart.
struct DiesOnRestartTracer : Tracer {
    void batch_end(BatchKind /*kind*/, int64_t iterations, bool /*improved*/) override {
        restarted = restarted || iterations < last_iterations;
        last_iterations = iterations;
        if (restarted) {
            throw std::bad_alloc();
        }
    }
    int64_t last_iterations = 0;
    bool restarted = false;
};

}  // namespace

TEST_CASE("a portfolio whose worker cannot allocate reports it", "[parallel][workers]") {
    // Worker 1 throws bad_alloc on its first batch of every attempt, exhausts its
    // retries and contributes nothing. Without the accounting (#170) the
    // result is indistinguishable from a healthy 3-worker run.
    constexpr int kThreads = 3;
    ParallelConfig pc;
    pc.n_threads = kThreads;
    pc.tracer_factory = fail_worker(/*victim=*/1, /*spared=*/0);
    ParallelSearch ps(kThreads);
    SearchResult r;
    REQUIRE_NOTHROW(r = ps.solve([] { return quadratic_model(); }, /*time_limit=*/0.3,
                                 /*seed=*/42, SearchConfig{}, /*hook_factory=*/nullptr,
                                 /*lns_factory=*/nullptr, /*callback=*/nullptr, pc));
    REQUIRE(r.feasible);  // the survivors still answered
    REQUIRE(r.workers_launched == kThreads);
    REQUIRE(r.workers_completed == kThreads - 1);
    REQUIRE(r.worker_failures.size() == 1);
    const WorkerFailure& f = r.worker_failures.front();
    REQUIRE(f.worker == 1);
    REQUIRE_FALSE(f.produced_result);
    REQUIRE(f.reason == std::string(std::bad_alloc().what()));
}

TEST_CASE("a worker that dies on a restart is not counted as completed", "[parallel][workers]") {
    // The worker returns one whole solve, so it PRODUCED a result, and then dies
    // on its restart: it searched for part of the budget only, which is what a
    // row claiming it as a thread would get wrong. An attempt is capped at 50 FJ
    // iterations in batches of 10, so it spans several batches and its count
    // climbs; the restart's first batch reports a lower count, which is where
    // DiesOnRestartTracer throws. One restart is all it takes, so no clock
    // decides whether the throw lands.
    constexpr int kThreads = 2;
    SearchConfig config;
    config.max_iterations = 50;
    config.batch_iterations = 10;
    ParallelConfig pc;
    pc.n_threads = kThreads;
    pc.tracer_factory = [](int worker) -> std::unique_ptr<Tracer> {
        if (worker != 1) {
            return nullptr;
        }
        return std::make_unique<DiesOnRestartTracer>();
    };
    ParallelSearch ps(kThreads);
    SearchResult r;
    REQUIRE_NOTHROW(r = ps.solve([] { return quadratic_model(); }, /*time_limit=*/0.5,
                                 /*seed=*/42, config, /*hook_factory=*/nullptr,
                                 /*lns_factory=*/nullptr, /*callback=*/nullptr, pc));
    REQUIRE(r.workers_launched == kThreads);
    REQUIRE(r.workers_completed == kThreads - 1);
    REQUIRE(r.worker_failures.size() == 1);
    REQUIRE(r.worker_failures.front().worker == 1);
    REQUIRE(r.worker_failures.front().produced_result);
}

TEST_CASE("a worker that recovers from a throw still completes", "[parallel][workers]") {
    // One transient failure per worker, then fine: every worker's last attempt
    // returned, so every worker completed and none is listed. Red-checked: a
    // run_worker that kept the recovered-from exception instead of clearing it on
    // the next successful attempt listed both workers here as failed.
    auto hook_factory = [](Model&) -> std::shared_ptr<InnerSolverHook> {
        return std::make_shared<FlakyHook>(1);
    };
    constexpr int kThreads = 2;
    ParallelConfig pc;
    pc.n_threads = kThreads;
    ParallelSearch ps(kThreads);
    SearchResult r;
    REQUIRE_NOTHROW(r = ps.solve([] { return quadratic_model(); }, /*time_limit=*/0.5,
                                 /*seed=*/42, SearchConfig{}, hook_factory,
                                 /*lns_factory=*/nullptr, /*callback=*/nullptr, pc));
    REQUIRE(r.feasible);
    REQUIRE(r.workers_launched == kThreads);
    REQUIRE(r.workers_completed == kThreads);
    REQUIRE(r.worker_failures.empty());
}

TEST_CASE("workers a solved feasibility model never needed still completed",
          "[parallel][workers]") {
    // No objective, so the first worker to reach a feasible point ends the run
    // and its peers typically stop before their first attempt. Nothing failed:
    // counting them as lost flags every easy run (the CLI warned "1 of 8
    // completed" on examples/nqueens.cbls). Red-checked: under a definition that
    // required a returned attempt this reported 1 or 2 of 8.
    auto feasibility_model = [] {
        Model m;
        auto x = m.int_var(0, 100);
        auto y = m.int_var(0, 100);
        auto neg1 = m.constant(-1.0);
        auto three = m.constant(3.0);
        m.add_constraint(m.sum({three, m.prod(neg1, x), m.prod(neg1, y)}));  // x + y >= 3
        m.close();
        return m;
    };
    constexpr int kThreads = 8;
    ParallelSearch ps(kThreads);
    const SearchResult r = ps.solve(feasibility_model, /*time_limit=*/5.0, /*seed=*/42);
    REQUIRE(r.termination == TerminationReason::Feasible);
    REQUIRE(r.workers_launched == kThreads);
    REQUIRE(r.workers_completed == kThreads);
    REQUIRE(r.worker_failures.empty());
}

TEST_CASE("a single-threaded solve reports one completed worker", "[parallel][workers]") {
    Model m = quadratic_model();
    const SearchResult single = solve(m, /*time_limit=*/0.1, /*seed=*/42);
    REQUIRE(single.workers_launched == 1);
    REQUIRE(single.workers_completed == 1);
    REQUIRE(single.worker_failures.empty());

    // And a healthy portfolio reports every worker it launched.
    constexpr int kThreads = 3;
    ParallelSearch ps(kThreads);
    const SearchResult portfolio = ps.solve([] { return quadratic_model(); }, 0.2, 42);
    REQUIRE(portfolio.workers_launched == kThreads);
    REQUIRE(portfolio.workers_completed == kThreads);
    REQUIRE(portfolio.worker_failures.empty());
}

TEST_CASE("a portfolio cancelled before it starts still accounts for its workers",
          "[parallel][workers]") {
    // The host cancelled before any worker began, so none searched and the
    // portfolio returns its EMPTY result. That path fills the accounting too:
    // nothing failed and nothing was left undone, so every worker completed.
    StopToken token;
    token.request();
    constexpr int kThreads = 3;
    ParallelConfig pc;
    pc.n_threads = kThreads;
    pc.stop = token;
    ParallelSearch ps(kThreads);
    const SearchResult r = ps.solve([] { return quadratic_model(); }, /*time_limit=*/5.0,
                                    /*seed=*/42, SearchConfig{}, /*hook_factory=*/nullptr,
                                    /*lns_factory=*/nullptr, /*callback=*/nullptr, pc);
    REQUIRE(r.termination == TerminationReason::Cancelled);
    REQUIRE(r.best_state.values.empty());  // the empty-portfolio path, not a run
    REQUIRE(r.workers_launched == kThreads);
    REQUIRE(r.workers_completed == kThreads);
    REQUIRE(r.worker_failures.empty());
}

// ---------------------------------------------------------------------------
// The shared objective bound (#179)
// ---------------------------------------------------------------------------

namespace {

// The bound a feasible objective earns; search.cpp's objective_bound_below. The
// covering MIP below has an integral objective (integer columns, integer
// costs), so since #211 that is the next integer down.
double bound_below(double obj) {
    return obj - 1.0;
}

// A small covering MIP with a LINEAR objective: 40 integer columns in [0, 10],
// ten rows `sum a_ij x_j >= 60` with a_ij in {0..3}, minimise `sum c_j x_j` with
// c_j in {1..9}. Coefficients from a fixed LCG, so the model is the same on
// every platform.
//
// Linear on purpose. The balanced sum-of-squares models above are a trap for
// this mechanism specifically: there, raising a column by one costs the
// objective row exactly what it saves the covering row, so once a shared bound
// leaves both rows violated FJ sits on an exact tie that bumping both weights
// can never break, and the worker stops moving. That is a property of the
// unit-coefficient model, not of the bound; it does not arise here.
//
// Iteration-budgeted, the single-threaded search reaches 95 at seed 5 on this
// model, from a first incumbent near 177. `continuous` makes the columns floats
// in [0, 10], so the objective is continuous and its bound step adapts (#241).
Model cover_model_of(bool continuous) {
    constexpr int kCols = 40;
    constexpr int kRows = 10;
    uint32_t state = 12345;
    auto draw = [&state](int k) {
        state = (state * 1664525U) + 1013904223U;
        return static_cast<int>((state >> 8U) % static_cast<uint32_t>(k));
    };
    Model m;
    std::vector<int32_t> xs;
    xs.reserve(kCols);
    for (int j = 0; j < kCols; ++j) {
        xs.push_back(continuous ? m.float_var(0.0, 10.0) : m.int_var(0, 10));
    }
    for (int i = 0; i < kRows; ++i) {
        std::vector<int32_t> row{m.constant(60.0)};
        for (int j = 0; j < kCols; ++j) {
            const int a = draw(4);
            if (a != 0) {
                row.push_back(m.prod(m.constant(-static_cast<double>(a)), xs[j]));
            }
        }
        m.add_constraint(m.sum(row));  // 60 - sum a_ij x_j <= 0
    }
    std::vector<int32_t> cost;
    cost.reserve(kCols);
    for (int j = 0; j < kCols; ++j) {
        cost.push_back(m.prod(m.constant(static_cast<double>(1 + draw(9))), xs[j]));
    }
    m.minimize(m.sum(cost));
    m.close();
    return m;
}

Model cover_model() {
    return cover_model_of(/*continuous=*/false);
}

// A peer's submission, by objective. No adoptable state -- an empty one, which
// adopt_from_pool's width guard refuses -- so the pool can reach the bound only
// through the mechanism under test, never through a restart onto the point.
Solution peer_solution(double objective) {
    Solution s;
    s.objective = objective;
    s.feasible = true;
    s.violation = 0.0;
    return s;
}

// A peer, played by the tracer: after batch `submit_after` it submits `gift`,
// exactly as a portfolio worker's record_best would. Every batch_end also
// samples the search's live objective bound. batch_end fires after
// record_best, so sample i is the bound batch i + 1 starts from, before any
// shared tightening at that boundary.
class PeerAtBatch : public Tracer {
public:
    PeerAtBatch(const Model& model, SolutionPool& pool, Solution gift, size_t submit_after)
        : model_(model), pool_(pool), gift_(std::move(gift)), submit_after_(submit_after) {}

    void batch_end(BatchKind /*kind*/, int64_t /*iterations*/, bool /*improved*/) override {
        bounds.push_back(model_.objective_bound());
        if (bounds.size() == submit_after_) {
            pool_.submit(gift_);
        }
    }

    std::vector<double> bounds;

private:
    const Model& model_;
    SolutionPool& pool_;
    Solution gift_;
    size_t submit_after_;
};

// Per batch: the objectives record_best recorded, whether the loop counted the
// batch as an improvement, and whether a kick followed it (a kick fires after
// batch_end; every full-period step shrink comes right before one).
class BatchLedger : public PeerAtBatch {
public:
    using PeerAtBatch::PeerAtBatch;
    void new_best(double objective, double /*seconds*/) override { pending_.push_back(objective); }
    void batch_end(BatchKind kind, int64_t iterations, bool improved) override {
        recorded.push_back(pending_);
        pending_.clear();
        improved_flags.push_back(improved);
        kicked_after.push_back(false);
        PeerAtBatch::batch_end(kind, iterations, improved);
    }
    void kick(KickKind /*kind*/) override {
        if (!kicked_after.empty()) {
            kicked_after.back() = true;
        }
    }
    std::vector<std::vector<double>> recorded;
    std::vector<bool> improved_flags;
    std::vector<bool> kicked_after;

private:
    std::vector<double> pending_;
};

struct SharedBoundRun {
    SearchResult result;
    std::vector<double> bounds;
};

constexpr double kPeerObjective = 95.0;

// Enough batches of 100 for the claims below, and no more: cover_model costs
// ~0.25 ms per GLS iteration, so the budget sets these tests' wall time.
constexpr int64_t kSharedBoundIterations = 2500;

// Capacity one: the peer's entry, being the best, is the only thing a draw can
// return, and its width is refused -- so every full-period kick falls through
// to an ordinary one.
SharedBoundRun run_with_peer(bool share) {
    SolutionPool pool(1);
    SearchCoordination coord;
    coord.pool = &pool;
    coord.share_objective_bound = share;

    Model m = cover_model();
    PeerAtBatch peer(m, pool, peer_solution(kPeerObjective), /*submit_after=*/1);
    SearchConfig config;
    config.max_iterations = kSharedBoundIterations;
    config.batch_iterations = 100;
    config.tracer = &peer;
    SharedBoundRun run;
    run.result =
        solve(m, /*time_limit=*/0.0, /*seed=*/5, nullptr, nullptr, 3, nullptr, config, &coord);
    run.bounds = peer.bounds;
    return run;
}

// Plays a peer from INSIDE record_best's window: polish_and_record calls
// record_best, then the hook, then record_best again. On its first call this
// submits the peer's objective and then makes a genuine improvement -- drops one
// unit of the first column it can without leaving the feasible region -- so the
// second record_best records an own best that is still WORSE than the peer's.
// That is the event whose bound must not loosen the shared one.
class PeerThenImprove : public InnerSolverHook {
public:
    PeerThenImprove(SolutionPool& pool, double peer_objective)
        : pool_(pool), peer_objective_(peer_objective) {}

    void solve(Model& model, ViolationManager& /*vm*/,
               const std::vector<int32_t>& /*last_changed_vars*/, StopRef /*stop*/) override {
        if (!submitted_) {
            pool_.submit(peer_solution(peer_objective_));
            submitted_ = true;
        }
        for (int32_t v = 0; v < static_cast<int32_t>(model.num_vars()); ++v) {
            const double before = model.var(v).value;
            if (before < 1.0) {
                continue;
            }
            model.var_mut(v).value = before - 1.0;
            full_evaluate(model);
            if (real_rows_hold(model)) {
                return;
            }
            model.var_mut(v).value = before;
            full_evaluate(model);
        }
    }

private:
    static bool real_rows_hold(const Model& model) {
        const auto& cids = model.constraint_ids();
        for (size_t c = 0; c < cids.size(); ++c) {
            if (static_cast<int32_t>(c) != model.objective_constraint_idx() &&
                model.node_value(cids[c]) > 1e-9) {
                return false;
            }
        }
        return true;
    }

    SolutionPool& pool_;
    double peer_objective_;
    bool submitted_ = false;
};

}  // namespace

TEST_CASE("a worker's bound follows a peer's better solution and stays under it",
          "[parallel][coord][shared_bound]") {
    const double cap = bound_below(kPeerObjective);
    const SharedBoundRun on = run_with_peer(/*share=*/true);
    REQUIRE(on.result.feasible);
    REQUIRE(on.bounds.size() > 5);
    // Before the peer, the worker's own first incumbent set a looser bound: the
    // peer really was ahead of it.
    REQUIRE(std::isfinite(on.bounds[0]));
    REQUIRE(on.bounds[0] > cap);
    // From the batch after the submit onward the bound sits at or under the cap
    // the peer's objective earns, and it never steps back up.
    for (size_t i = 1; i < on.bounds.size(); ++i) {
        INFO("after batch " << i + 1 << ": bound " << on.bounds[i] << ", cap " << cap
                            << ", previous " << on.bounds[i - 1]);
        REQUIRE(on.bounds[i] <= cap);
        if (i > 1) {
            REQUIRE(on.bounds[i] <= on.bounds[i - 1]);
        }
    }
    const SearchCounters& c = on.result.counters;
    REQUIRE(c.shared_bound_tightenings > 0);
    // Zero by construction with sharing on (the sync closes the gap at the
    // boundary it would start a behind batch on); pinned so the counter's
    // documented meaning cannot drift.
    REQUIRE(c.bound_behind_global_batches == 0);
    REQUIRE(c.bound_behind_global_seconds == 0.0);
}

TEST_CASE("with sharing off a worker runs behind the global bound",
          "[parallel][coord][shared_bound]") {
    // The control arm, and the switch the A/B rests on: same run, sharing off.
    // The bound follows the worker's own incumbents alone, so right after the
    // submit it is still above the peer's cap, and the engagement counters
    // measure the opportunity the mechanism would have taken.
    const double cap = bound_below(kPeerObjective);
    const SharedBoundRun off = run_with_peer(/*share=*/false);
    REQUIRE(off.result.feasible);
    REQUIRE(off.bounds.size() > 2);
    REQUIRE(off.bounds[1] > cap);
    const SearchCounters& c = off.result.counters;
    REQUIRE(c.shared_bound_tightenings == 0);
    REQUIRE(c.own_best_behind_global > 0);
    REQUIRE(c.bound_behind_global_batches > 0);
    // Clockless run: the seconds are gated off, like inner_solver_seconds.
    REQUIRE(c.bound_behind_global_seconds == 0.0);
}

TEST_CASE("a shared bound is never loosened by the worker's own worse incumbent",
          "[parallel][coord][shared_bound]") {
    skip_unless_libstdcxx_rng();
    // record_best derives `obj - eps` from each new OWN best. The peer's
    // objective lands between the two record_best calls of the first feasible
    // batch, and the hook's improvement is still worse than it, so the second
    // call records an own best behind the global one. Without the shared cap in
    // record_best that call sets the bound from its own, worse objective, and
    // the first sample below is above the cap.
    const double cap = bound_below(kPeerObjective);
    SolutionPool pool(1);
    SearchCoordination coord;
    coord.pool = &pool;
    PeerThenImprove hook(pool, kPeerObjective);
    Model m = cover_model();
    PeerAtBatch sampler(m, pool, peer_solution(kPeerObjective),
                        /*submit_after=*/0);  // samples only; the hook is the peer
    SearchConfig config;
    config.max_iterations = kSharedBoundIterations;
    config.batch_iterations = 100;
    config.tracer = &sampler;
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/5, &hook, nullptr, 3, nullptr, config, &coord);
    REQUIRE(r.feasible);
    // The event happened -- otherwise this proves nothing.
    REQUIRE(r.counters.own_best_behind_global > 0);
    // And it was record_best's cap that MOVED the bound, exactly once: the peer
    // landed between the two record_best calls of one batch, so the second call
    // took the bound from the worker's own objective to the cap, and every
    // later boundary found it already there (the worker then passes the peer).
    // The batch-boundary sync therefore never counts here; only record_best's
    // own tally can make this 1.
    REQUIRE(r.counters.shared_bound_tightenings == 1);
    // Every sample from the first feasible batch on: the bound never sits above
    // the cap, and never steps back up.
    size_t first = 0;
    while (first < sampler.bounds.size() && !std::isfinite(sampler.bounds[first])) {
        ++first;
    }
    REQUIRE(first < sampler.bounds.size());
    for (size_t i = first; i < sampler.bounds.size(); ++i) {
        INFO("after batch " << i + 1 << ": bound " << sampler.bounds[i] << ", cap " << cap);
        REQUIRE(sampler.bounds[i] <= cap);
        if (i > first) {
            REQUIRE(sampler.bounds[i] <= sampler.bounds[i - 1]);
        }
    }
}

TEST_CASE("a lone worker's own incumbents leave its trajectory unchanged",
          "[parallel][coord][shared_bound]") {
    // With only this worker submitting, the global best IS its own best, so the
    // shared cap never binds and the sync never fires: sharing on and off must be
    // bit-identical. Together with "a null SearchCoordination leaves the search
    // bit-identical" above, this is what keeps --threads 1 -- which passes no
    // coordination at all -- on its old trajectory.
    auto run = [](bool share) {
        SolutionPool pool(10);
        SearchCoordination coord;
        coord.pool = &pool;
        coord.share_objective_bound = share;
        SearchConfig config;
        config.max_iterations = kSharedBoundIterations;
        config.batch_iterations = 100;
        config.perturbation_period = 2;  // adoption is exercised too
        Model m = cover_model();
        return solve(m, /*time_limit=*/0.0, /*seed=*/17, nullptr, nullptr, 3, nullptr, config,
                     &coord);
    };
    const SearchResult on = run(true);
    const SearchResult off = run(false);
    REQUIRE(on.feasible);
    REQUIRE(on.perturbations > 0);
    REQUIRE(on.iterations == off.iterations);
    REQUIRE(on.objective == off.objective);
    REQUIRE(on.best_state.values == off.best_state.values);
    REQUIRE(on.perturbations == off.perturbations);
    REQUIRE(on.counters.shared_bound_tightenings == 0);
    REQUIRE(on.counters.own_best_behind_global == 0);
    REQUIRE(on.counters.bound_behind_global_batches == 0);
}

// Watches #241's adaptive step from outside: whether some batch ended with the
// bound closer below the incumbent than the 1e-3 step puts it -- a stall shrank
// the step -- and a new best came after it.
class ShrinkThenBest : public Tracer {
public:
    explicit ShrinkThenBest(const Model& model) : model_(model) {}

    void new_best(double objective, double /*seconds*/) override {
        best_ = objective;
        seen = seen || shrunk_;
    }

    void batch_end(BatchKind /*kind*/, int64_t /*iterations*/, bool /*improved*/) override {
        const double gap = best_ - model_.objective_bound();
        shrunk_ = shrunk_ || (std::isfinite(best_) && gap < 0.5e-3 * (std::abs(best_) + 1.0));
    }

    bool seen = false;

private:
    const Model& model_;
    double best_ = std::numeric_limits<double>::infinity();
    bool shrunk_ = false;
};

TEST_CASE("a lone worker's own incumbents leave a continuous objective's trajectory unchanged",
          "[parallel][coord][shared_bound]") {
    // The same claim on a continuous objective, whose bound step adapts (#241).
    // A new best after a stall is bounded at the shrunk step and then grows it,
    // so the bound sits closer below the global best -- this worker's own --
    // than bound_below(global) at the grown step. The sync must not read that as
    // a peer to tighten towards: sharing on and off stay bit-identical.
    auto run = [](bool share) {
        SolutionPool pool(10);
        SearchCoordination coord;
        coord.pool = &pool;
        coord.share_objective_bound = share;
        Model m = cover_model_of(/*continuous=*/true);
        ShrinkThenBest watch(m);
        SearchConfig config;
        // 200 batches: at kSharedBoundIterations no best follows a shrink at
        // this seed. The continuous model runs them in ~0.1 s.
        config.max_iterations = 20000;
        config.batch_iterations = 100;
        config.perturbation_period = 2;
        config.tracer = &watch;
        SearchResult r =
            solve(m, /*time_limit=*/0.0, /*seed=*/17, nullptr, nullptr, 3, nullptr, config, &coord);
        return std::make_pair(r, watch.seen);
    };
    const auto [on, on_seen] = run(true);
    const auto [off, off_seen] = run(false);
    REQUIRE(on.feasible);
    // The event happened -- otherwise this proves nothing.
    REQUIRE(off_seen);
    REQUIRE(on_seen == off_seen);
    REQUIRE(on.iterations == off.iterations);
    REQUIRE(on.objective == off.objective);
    REQUIRE(on.best_state.values == off.best_state.values);
    REQUIRE(on.perturbations == off.perturbations);
    REQUIRE(on.counters.shared_bound_tightenings == 0);
    REQUIRE(on.counters.own_best_behind_global == 0);
    REQUIRE(on.counters.bound_behind_global_batches == 0);
    REQUIRE(off.counters.bound_behind_global_batches == 0);
}

TEST_CASE("one peer improvement is one shared tightening on a continuous objective",
          "[parallel][coord][shared_bound]") {
    skip_unless_libstdcxx_rng();
    // A peer far ahead, submitted once. Every own best after it is behind the
    // peer and is bounded at the shared cap, then grows the step (#241), so the
    // cap at the grown step sits under the bound. That is no peer moving the
    // bound: neither the sync nor record_best may tighten or count on it, and
    // record_best may not report such a best as an improvement either (#179's
    // rule, as in "an own best behind the shared bound is not an improvement").
    auto run = [](Model& m, SolutionPool& pool, Tracer* tracer) {
        SearchCoordination coord;
        coord.pool = &pool;
        SearchConfig config;
        config.max_iterations = 20000;  // as in the lone-worker test above
        config.batch_iterations = 100;
        config.perturbation_period = 2;
        config.tracer = tracer;
        return solve(m, /*time_limit=*/0.0, /*seed=*/17, nullptr, nullptr, 3, nullptr, config,
                     &coord);
    };
    SolutionPool lone_pool(10);
    Model lone_model = cover_model_of(/*continuous=*/true);
    const SearchResult lone = run(lone_model, lone_pool, nullptr);
    REQUIRE(lone.feasible);
    // Below anything the worker found alone, so it stays behind the peer.
    const double peer = lone.objective - 1.0;
    SolutionPool pool(10);
    Model m = cover_model_of(/*continuous=*/true);
    BatchLedger gift(m, pool, peer_solution(peer), /*submit_after=*/1);
    const SearchResult r = run(m, pool, &gift);
    REQUIRE(r.feasible);
    CAPTURE(peer, r.objective);
    // The event happened -- otherwise this proves nothing.
    REQUIRE(r.counters.own_best_behind_global > 1);
    REQUIRE(r.perturbations > 0);
    REQUIRE(r.counters.shared_bound_tightenings == 1);
    // From batch 2 on the bound took its cap from the peer, so a batch whose
    // every record is behind it moved nothing.
    bool grown = false;
    for (size_t i = 1; i < gift.recorded.size(); ++i) {
        const auto& objs = gift.recorded[i];
        if (objs.empty() ||
            !std::all_of(objs.begin(), objs.end(), [peer](double o) { return o > peer; })) {
            continue;
        }
        INFO("batch " << i + 1 << " recorded only behind-global own bests");
        REQUIRE_FALSE(gift.improved_flags[i]);
        // The case under test: the batch before recorded, so the step has grown
        // since the bound was written; the bound sits under the peer by less
        // than the 1e-3 step puts it, so it was written at a shrunk step (and
        // after the gift: batch 1's sample precedes it); and nothing rewrote it
        // between that sample and this batch -- the full-period shrink or an
        // adoption's re-grounding comes after batch_end and would reset the
        // step, always with a kick, and a shrink can write back the same value
        // (at the 1e-6 floor), so the kick is checked, not just the bound.
        // There the cap at the grown step sits under the bound.
        const double before = gift.bounds[i - 1];
        grown =
            grown || (!gift.recorded[i - 1].empty() && !gift.kicked_after[i - 1] && before < peer &&
                      peer - before < 0.9e-3 * (std::abs(peer) + 1.0) && gift.bounds[i] == before);
    }
    REQUIRE(grown);
}

// Each new best's bound gap, relative: (obj - bound) / (|obj| + 1), read when
// record_best reports it -- the bound it set, at the step that found it.
class BestSteps : public Tracer {
public:
    explicit BestSteps(const Model& model) : model_(model) {}

    void new_best(double objective, double /*seconds*/) override {
        steps.push_back((objective - model_.objective_bound()) / (std::abs(objective) + 1.0));
    }

    std::vector<double> steps;

private:
    const Model& model_;
};

TEST_CASE("a new best doubles a shrunk continuous step up to 1e-3", "[search][objective]") {
    // #241's growth half: a stall divides the step by 10, each recorded
    // incumbent doubles it, capped at 1e-3. So consecutive bests' steps never
    // more than double, never pass 1e-3, and some best after a stall is bounded
    // at twice the step of the one before.
    Model m = cover_model_of(/*continuous=*/true);
    BestSteps watch(m);
    SearchConfig config;
    config.max_iterations = 20000;
    config.batch_iterations = 100;
    config.perturbation_period = 2;
    config.tracer = &watch;
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/17, nullptr, nullptr, 3, nullptr, config);
    REQUIRE(r.feasible);
    REQUIRE(watch.steps.size() > 1);
    bool doubled = false;
    for (size_t i = 0; i < watch.steps.size(); ++i) {
        CAPTURE(i, watch.steps[i]);
        REQUIRE(watch.steps[i] <= 1e-3 * (1.0 + 1e-6));
        if (i > 0) {
            REQUIRE(watch.steps[i] <= 2.0 * watch.steps[i - 1] * (1.0 + 1e-6));
            doubled = doubled || (watch.steps[i - 1] < 0.9e-3 &&
                                  std::abs(watch.steps[i] - (2.0 * watch.steps[i - 1])) <=
                                      1e-6 * watch.steps[i]);
        }
    }
    REQUIRE(doubled);
}

TEST_CASE("the pool's global best counts only feasible finite objectives", "[pool][shared_bound]") {
    SolutionPool pool(2);
    REQUIRE(std::isinf(pool.best_feasible_objective()));
    Solution closest;  // a closest-approach state: infeasible, better objective
    closest.objective = -100.0;
    closest.feasible = false;
    pool.submit(closest);
    REQUIRE(std::isinf(pool.best_feasible_objective()));
    Solution witness;  // #100's witness is shared as +inf
    witness.objective = std::numeric_limits<double>::infinity();
    witness.feasible = true;
    pool.submit(witness);
    REQUIRE(std::isinf(pool.best_feasible_objective()));
    pool.submit(peer_solution(5.0));
    REQUIRE(pool.best_feasible_objective() == 5.0);
    pool.submit(peer_solution(7.0));
    REQUIRE(pool.best_feasible_objective() == 5.0);  // never gets worse
}

TEST_CASE("a portfolio reports its shared-bound engagement", "[parallel][shared_bound]") {
    // End to end through ParallelSearch and the counters' merge, both arms. The
    // workers race on this model, so one of four is behind a peer at some
    // boundary in any run; which one, and how often, is nondeterministic.
    auto run = [](bool share) {
        ParallelConfig pc;
        pc.n_threads = 4;
        pc.share_objective_bound = share;
        SearchConfig config;
        config.max_iterations = kSharedBoundIterations;
        config.batch_iterations = 100;
        ParallelSearch ps(4);
        return ps.solve(cover_model, /*time_limit=*/0.0, /*seed=*/1, config, nullptr, nullptr,
                        nullptr, pc);
    };
    const SearchResult on = run(true);
    REQUIRE(on.feasible);
    REQUIRE(on.counters.shared_bound_tightenings > 0);
    const SearchResult off = run(false);
    REQUIRE(off.feasible);
    REQUIRE(off.counters.shared_bound_tightenings == 0);
    REQUIRE(off.counters.bound_behind_global_batches > 0);
}

namespace {

// Drops one unit of the first column it can without leaving the feasible
// region: a genuine own improvement on every feasible batch, which is how the
// test below gets own bests recorded BEHIND a global best the bound already
// sits at.
class ImproveByOne : public InnerSolverHook {
public:
    void solve(Model& model, ViolationManager& /*vm*/,
               const std::vector<int32_t>& /*last_changed_vars*/, StopRef /*stop*/) override {
        for (int32_t v = 0; v < static_cast<int32_t>(model.num_vars()); ++v) {
            const double before = model.var(v).value;
            if (before < 1.0) {
                continue;
            }
            model.var_mut(v).value = before - 1.0;
            full_evaluate(model);
            const auto& cids = model.constraint_ids();
            bool holds = true;
            for (size_t c = 0; c < cids.size() && holds; ++c) {
                holds = static_cast<int32_t>(c) == model.objective_constraint_idx() ||
                        model.node_value(cids[c]) <= 1e-9;
            }
            if (holds) {
                return;
            }
            model.var_mut(v).value = before;
            full_evaluate(model);
        }
    }
};

// Samples the bound the moment an adoption has re-grounded it.
class AdoptWatcher : public Tracer {
public:
    explicit AdoptWatcher(const Model& model) : model_(model) {}
    void kick(KickKind kind) override {
        if (kind == KickKind::Adopt) {
            bounds.push_back(model_.objective_bound());
        }
    }
    std::vector<double> bounds;

private:
    const Model& model_;
};

}  // namespace

TEST_CASE("an own best behind the shared bound is not an improvement",
          "[parallel][coord][shared_bound]") {
    // With sharing on, a worker whose bound already sits at the peer's cap and
    // records an own best worse than the peer is recording a point the portfolio
    // had beaten, under a bound that did not move. It stays the incumbent, but
    // the loop must not treat it as a new best -- that would reset the GLS
    // weights and the stagnation count, postponing the adoption that would move
    // this worker on. Return true from record_best there and the ledger below
    // shows such a batch flagged `improved`.
    //
    // The peer claims 30, below anything this model reaches: at the realistic
    // 95 the worker jumps straight under the peer at the first boundary and never
    // records a behind point again, so there would be nothing to check. A peer
    // this far ahead keeps every later own best behind it.
    constexpr double kFarPeer = 30.0;
    SolutionPool pool(1);
    SearchCoordination coord;
    coord.pool = &pool;
    ImproveByOne hook;
    Model m = cover_model();
    BatchLedger ledger(m, pool, peer_solution(kFarPeer), /*submit_after=*/1);
    SearchConfig config;
    config.max_iterations = kSharedBoundIterations;
    config.batch_iterations = 100;
    config.tracer = &ledger;
    // Seed 1 since #206: at seed 5 the fixed scan-set sampling records nothing
    // after batch 1, so the case never happens (seeds 1, 7, 8 and 9 of 1-12
    // produce it).
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/1, &hook, nullptr, 3, nullptr, config, &coord);
    REQUIRE(r.feasible);
    int behind_batches = 0;
    // From batch 2 on the bound is at the cap before the batch starts, so a
    // batch whose every record is behind the peer moved nothing.
    for (size_t i = 1; i < ledger.recorded.size(); ++i) {
        const auto& objs = ledger.recorded[i];
        if (objs.empty() ||
            !std::all_of(objs.begin(), objs.end(), [](double o) { return o > kFarPeer; })) {
            continue;
        }
        ++behind_batches;
        INFO("batch " << i + 1 << " recorded only behind-global own bests");
        REQUIRE_FALSE(ledger.improved_flags[i]);
    }
    REQUIRE(behind_batches > 0);  // the case happened, or this proves nothing
}

TEST_CASE("an adoption does not loosen a shared bound", "[parallel][coord][shared_bound]") {
    // The re-grounding after an adoption derives the bound from the tighter of
    // the adopted point and the worker's own best -- both behind the peer here.
    // The peer's entry is a full-width, feasible state (every column at 10) whose
    // submitted objective, 30, is far better than its true one on this model --
    // and than anything this model reaches, so the worker's own best stays
    // behind it too (at 95 the worker passes the peer early, and its own best
    // alone would then keep the re-grounded bound under the cap). The pool's G
    // comes from the submitter, the re-grounding from this model's own
    // evaluation, and the two disagree exactly where the cap matters. Drop the
    // shared cap from reground_objective_bound_after_adoption and the bound
    // sampled right after each adoption sits above it.
    constexpr double kFarPeer = 30.0;
    const double cap = bound_below(kFarPeer);
    Model donor = cover_model();
    Solution peer = peer_solution(kFarPeer);
    peer.state = donor.copy_state();
    std::fill(peer.state.values.begin(), peer.state.values.end(), 10.0);

    SolutionPool pool(1);  // the peer stays the only entry, so every draw is it
    pool.submit(peer);
    SearchCoordination coord;
    coord.pool = &pool;
    Model m = cover_model();
    AdoptWatcher watcher(m);
    SearchConfig config;
    config.max_iterations = kSharedBoundIterations;
    config.batch_iterations = 100;
    config.perturbation_period = 2;
    config.lns_interval = 0;
    config.tracer = &watcher;
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/5, nullptr, nullptr, 0, nullptr, config, &coord);
    REQUIRE(r.feasible);
    REQUIRE_FALSE(watcher.bounds.empty());  // adoptions happened
    for (double b : watcher.bounds) {
        INFO("bound after adoption " << b << ", cap " << cap);
        REQUIRE(b <= cap);
    }
}

TEST_CASE("a shared bound reaches a worker before its first feasible point",
          "[parallel][coord][shared_bound]") {
    // The case the batch-boundary sync exists for, and the one where the FJ
    // rebuild after it is load-bearing. The worker's own bound is +inf until it
    // is feasible, so the objective row is SATISFIED and out of FJ's violated
    // set; the peer's tighter bound makes it violated. Feasibility here needs
    // only `y`, which the objective does not read, so a search blind to the
    // row repairs `y`, never touches `x`, and reports its first feasible point
    // at objective 0.
    //
    // Delete the sync_shared_bound() call, or only the fj_.resync() after the
    // tightening, and the first feasible objective is 0 -- the control arm's
    // value, asserted below so the test cannot pass by the model alone.
    auto build = []() {
        Model m;
        auto y1 = m.int_var(0, 10);
        auto y2 = m.int_var(0, 10);
        auto neg1 = m.constant(-1.0);
        m.add_constraint(m.sum({m.constant(5.0), m.prod(neg1, y1), m.prod(neg1, y2)}));
        std::vector<int32_t> cost;
        cost.reserve(10);
        for (int j = 0; j < 10; ++j) {
            cost.push_back(m.prod(neg1, m.int_var(0, 10)));  // minimise -sum x
        }
        m.minimize(m.sum(cost));
        m.close();
        return m;
    };
    auto first_feasible = [&build](bool share) {
        SolutionPool pool(1);
        pool.submit(peer_solution(-50.0));  // already ahead before the first batch
        SearchCoordination coord;
        coord.pool = &pool;
        coord.share_objective_bound = share;
        SearchConfig config;
        config.max_iterations = 2000;
        config.batch_iterations = 100;
        Model m = build();
        const SearchResult r =
            solve(m, /*time_limit=*/0.0, /*seed=*/5, nullptr, nullptr, 3, nullptr, config, &coord);
        REQUIRE(r.feasible);
        return r.first_feasible_objective;
    };
    REQUIRE(first_feasible(/*share=*/false) == 0.0);
    REQUIRE(first_feasible(/*share=*/true) < 0.0);
}

TEST_CASE("an own best that ties the shared bound still counts as an improvement",
          "[parallel][coord][shared_bound]") {
    skip_unless_libstdcxx_rng();
    // Pins a KNOWN ASYMMETRY of the measured treatment arm (#179), not a design
    // goal. With sharing on, an own best EQUAL to the portfolio's best is not
    // "behind" it, so record_best returns true -- weights and stagnation reset --
    // although the bound, already at the peer's cap, does not move. A behind own
    // best under an unmoved bound returns false ("an own best behind the shared
    // bound is not an improvement"). The A/B was measured with this tie
    // behaviour; change it deliberately, with a re-measurement, or not at all.
    //
    // The peer's 65 is an objective this worker records exactly, at seed 5, in
    // a batch that starts with the bound already at the cap 65 earns. (68
    // before #206, then 69; after #211 -- the integral objective's bound step
    // of 1, and FJ's sample of 5 -- a scan of 40-140 at seed 5 finds 65 alone.)
    // Compound moves are off, as when #179 was measured and the tie was found;
    // they became the engine default afterwards. The objective tie-break is off
    // for the same reason: it became the default at #226, after #179, and moves
    // which objective values this worker records.
    constexpr double kTiePeer = 65.0;
    SolutionPool pool(1);
    SearchCoordination coord;
    coord.pool = &pool;
    Model m = cover_model();
    BatchLedger ledger(m, pool, peer_solution(kTiePeer), /*submit_after=*/1);
    SearchConfig config;
    config.max_iterations = kSharedBoundIterations;
    config.batch_iterations = 100;
    config.tracer = &ledger;
    config.use_compound_moves = false;
    config.fj_objective_tie_break = false;
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/5, nullptr, nullptr, 3, nullptr, config, &coord);
    REQUIRE(r.feasible);
    int ties = 0;
    for (size_t i = 1; i < ledger.recorded.size(); ++i) {
        const auto& objs = ledger.recorded[i];
        const bool tie = std::find(objs.begin(), objs.end(), kTiePeer) != objs.end();
        if (!tie || ledger.bounds[i] != ledger.bounds[i - 1]) {
            continue;  // no tie, or the bound moved in this batch
        }
        ++ties;
        INFO("batch " << i + 1 << " recorded the tie under an unmoved bound");
        REQUIRE(ledger.improved_flags[i]);
    }
    REQUIRE(ties > 0);  // the scenario happened, or this pins nothing
}

TEST_CASE("the control arm times the batches it runs behind the global bound",
          "[parallel][coord][shared_bound]") {
    // bound_behind_global_seconds is gated on a wall clock, so the clockless
    // tests above see only its 0.0. With a deadline, a control-arm worker behind
    // a pre-seeded peer runs behind batches, and every one of them is timed.
    SolutionPool pool(1);
    pool.submit(peer_solution(kPeerObjective));
    SearchCoordination coord;
    coord.pool = &pool;
    coord.share_objective_bound = false;
    Model m = cover_model();
    SearchConfig config;
    config.batch_iterations = 100;
    const SearchResult r =
        solve(m, /*time_limit=*/0.3, /*seed=*/5, nullptr, nullptr, 3, nullptr, config, &coord);
    REQUIRE(r.counters.bound_behind_global_batches > 0);
    REQUIRE(r.counters.bound_behind_global_seconds > 0.0);
}

TEST_CASE("a pure-feasibility model ignores a shared objective",
          "[parallel][coord][shared_bound]") {
    // No objective, so no `obj <= bound` row: set_objective_bound would throw.
    // A pool holding a feasible finite objective -- which a caller-supplied
    // factory handing out different models could produce -- must leave the
    // search alone rather than end it with a logic_error.
    Model m;
    auto x = m.int_var(0, 10);
    auto y = m.int_var(0, 10);
    auto neg1 = m.constant(-1.0);
    m.add_constraint(m.sum({m.constant(5.0), m.prod(neg1, x), m.prod(neg1, y)}));
    m.close();
    SolutionPool pool(1);
    pool.submit(peer_solution(-50.0));
    SearchCoordination coord;
    coord.pool = &pool;
    SearchConfig config;
    config.max_iterations = 2000;
    const SearchResult r =
        solve(m, /*time_limit=*/0.0, /*seed=*/5, nullptr, nullptr, 3, nullptr, config, &coord);
    REQUIRE(r.feasible);
    REQUIRE(r.termination == TerminationReason::Feasible);
    REQUIRE(r.counters.shared_bound_tightenings == 0);
}

TEST_CASE("two infeasible answers are ranked by violation, not by objective", "[parallel]") {
    // An infeasible run reports objective +inf, so ranking two by objective
    // compares inf with inf and keeps whichever arrived first: the pool and a
    // worker's across-restarts accumulator could both return the farther
    // approach (#211). The lower violation must win, wherever it lands.
    constexpr double kInf = std::numeric_limits<double>::infinity();
    REQUIRE(cbls::ranks_before(false, kInf, 1.0, false, kInf, 5.0));
    REQUIRE_FALSE(cbls::ranks_before(false, kInf, 5.0, false, kInf, 1.0));
    REQUIRE(cbls::ranks_before(false, kInf, 1.0, false, kInf, std::nan("")));
    REQUIRE(cbls::ranks_before(true, 9.0, 0.0, false, 1.0, 0.5));
    REQUIRE(cbls::ranks_before(true, 1.0, 0.0, true, 2.0, 0.0));

    cbls::SolutionPool pool(4);
    cbls::Solution far;
    far.violation = 5.0;
    cbls::Solution near;
    near.violation = 1.0;
    pool.submit(far);
    pool.submit(near);
    const auto best = pool.best();
    if (!best.has_value()) {
        FAIL("the pool holds two solutions");
        return;
    }
    REQUIRE(best->violation == 1.0);
}

TEST_CASE("a non-positive batch_iterations is refused rather than run unbounded", "[parallel]") {
    // `batch_iterations <= 0` is refused at both entry points (#211): read as
    // "unlimited", a batch on an infeasible model under an iteration-only
    // budget never returns to the loop that counts max_iterations. A hang is
    // what the unfixed engine does here, so tests/CMakeLists.txt registers this
    // with a TIMEOUT as well.
    auto infeasible = []() {
        Model m;
        auto x = m.Int(0, 10, "x");
        m.add_constraint(x >= 20);
        m.close();
        return m;
    };
    for (const int64_t bad : {int64_t{0}, int64_t{-5}}) {
        SearchConfig config;
        config.max_iterations = 200;
        config.batch_iterations = bad;
        Model m = infeasible();
        REQUIRE_THROWS_AS(solve(m, /*time_limit=*/0.0, 42, nullptr, nullptr, 0, nullptr, config),
                          std::invalid_argument);
        ParallelConfig pc;
        pc.n_threads = 2;
        ParallelSearch ps(2);
        REQUIRE_THROWS_AS(
            ps.solve(infeasible, /*time_limit=*/0.0, 42, config, nullptr, nullptr, nullptr, pc),
            std::invalid_argument);
    }
}
