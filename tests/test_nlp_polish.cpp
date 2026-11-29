#include "test_helpers.h"

#include <catch2/catch_test_macros.hpp>
#include <cbls/cbls.h>
#include <cmath>
#include <cstdint>
#include <limits>

using namespace cbls;

namespace {

// x^2 + y^2 == r2 over Float x, y in [-3, 3], started at (0.5, 0.5).
struct CircleModel {
    Model m;
    int32_t x = 0;
    int32_t y = 0;

    // `open_row` also adds x <= +inf, a row that holds at a -inf residual.
    explicit CircleModel(double r2, bool open_row = false) {
        x = m.float_var(-3, 3);
        y = m.float_var(-3, 3);
        const int32_t two = m.constant(2);
        m.add_constraint(
            m.eq_expr(m.sum({m.pow_expr(x, two), m.pow_expr(y, two)}), m.constant(r2)));
        if (open_row) {
            m.add_constraint(m.leq(x, m.constant(std::numeric_limits<double>::infinity())));
        }
        m.close();
        m.var_mut(vid(x)).value = 0.5;
        m.var_mut(vid(y)).value = 0.5;
        full_evaluate(m);
    }
};

// min x + y s.t. x^2 + y^2 <= 1, with an Int k in [0, 5] the objective also
// reads; started at the feasible centre with k = 2. The optimum moves along the
// curved row to (-1/sqrt2, -1/sqrt2).
struct DiscModel {
    Model m;
    int32_t x = 0;
    int32_t y = 0;
    int32_t k = 0;

    DiscModel() {
        x = m.float_var(-2, 2);
        y = m.float_var(-2, 2);
        k = m.int_var(0, 5);
        const int32_t two = m.constant(2);
        m.add_constraint(m.leq(m.sum({m.pow_expr(x, two), m.pow_expr(y, two)}), m.constant(1)));
        m.minimize(m.sum({x, y, k}));
        m.close();
        m.var_mut(vid(x)).value = 0.0;
        m.var_mut(vid(y)).value = 0.0;
        m.var_mut(vid(k)).value = 2.0;
        full_evaluate(m);
    }
};

}  // namespace

TEST_CASE("NLP restore puts an infeasible point onto a nonlinear equality", "[nlp_polish]") {
    CircleModel c(4.0);
    ViolationManager vm(c.m);
    REQUIRE(vm.max_real_violation() > 1.0);
    NlpPolishHook hook;
    hook.restore_infeasible = true;
    REQUIRE(hook.wants_infeasible());
    hook.solve(c.m, vm);
    REQUIRE(hook.restore_runs == 1);
    REQUIRE(hook.restore_successes == 1);
    REQUIRE(vm.max_real_violation() <= kDefaultFeasibilityTolerance);
    const double xv = c.m.var(vid(c.x)).value;
    const double yv = c.m.var(vid(c.y)).value;
    REQUIRE(std::abs((xv * xv) + (yv * yv) - 4.0) <= kDefaultFeasibilityTolerance);
}

TEST_CASE("NLP restore is not blocked by a row with an absent upper bound", "[nlp_polish]") {
    CircleModel c(4.0, /*open_row=*/true);
    ViolationManager vm(c.m);
    NlpPolishHook hook;
    hook.restore_infeasible = true;
    hook.solve(c.m, vm);
    REQUIRE(hook.restore_successes == 1);
    REQUIRE(vm.max_real_violation() <= kDefaultFeasibilityTolerance);
}

TEST_CASE("NLP restore leaves the point as it was when it cannot reach the row", "[nlp_polish]") {
    // x^2 + y^2 == -1 has no real solution: every Gauss-Newton step fails to
    // satisfy it, so the start is put back bit for bit.
    CircleModel c(-1.0);
    ViolationManager vm(c.m);
    NlpPolishHook hook;
    hook.restore_infeasible = true;
    hook.solve(c.m, vm);
    REQUIRE(hook.restore_runs == 1);
    REQUIRE(hook.restore_successes == 0);
    REQUIRE(c.m.var(vid(c.x)).value == 0.5);
    REQUIRE(c.m.var(vid(c.y)).value == 0.5);
}

TEST_CASE("NLP hook without restore_infeasible gives an infeasible point the base descent",
          "[nlp_polish]") {
    // Called there only when the search's tolerance is looser than the hook's:
    // the point gets what FloatIntensifyHook would give it, neither NLP pass.
    CircleModel c(4.0);
    CircleModel base(4.0);
    ViolationManager vm(c.m);
    ViolationManager base_vm(base.m);
    NlpPolishHook hook;
    REQUIRE_FALSE(hook.wants_infeasible());
    hook.solve(c.m, vm);
    FloatIntensifyHook().solve(base.m, base_vm);
    REQUIRE(hook.restore_runs == 0);
    REQUIRE(hook.polish_runs == 0);
    REQUIRE(c.m.var(vid(c.x)).value == base.m.var(vid(base.x)).value);
    REQUIRE(c.m.var(vid(c.y)).value == base.m.var(vid(base.y)).value);
}

TEST_CASE("NLP restore does not keep a point that breaks a Neq row that held", "[nlp_polish]") {
    // x + y == 2 from (0, 0): the minimum-norm step lands on (1, 1), where
    // x != 1 fails, so the start is put back.
    Model m;
    const int32_t x = m.float_var(-3, 3);
    const int32_t y = m.float_var(-3, 3);
    m.add_constraint(m.eq_expr(m.sum({x, y}), m.constant(2)));
    m.add_constraint(m.neq(x, m.constant(1)));
    m.close();
    m.var_mut(vid(x)).value = 0.0;
    m.var_mut(vid(y)).value = 0.0;
    full_evaluate(m);
    ViolationManager vm(m);
    NlpPolishHook hook;
    hook.restore_infeasible = true;
    hook.min_call_seconds = 3600.0;
    hook.solve(m, vm);
    REQUIRE(hook.restore_runs == 1);
    REQUIRE(hook.restore_successes == 0);
    REQUIRE(m.var(vid(x)).value == 0.0);
    REQUIRE(m.var(vid(y)).value == 0.0);
}

TEST_CASE("NLP polish follows a curved active row and keeps the point feasible", "[nlp_polish]") {
    DiscModel d;
    ViolationManager vm(d.m);
    NlpPolishHook hook;
    hook.min_call_seconds = 3600.0;  // no deschedule can spend the call's budget
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 1);
    REQUIRE(hook.polish_improvements == 1);
    REQUIRE(vm.max_real_violation() <= kDefaultFeasibilityTolerance);
    // The discrete variable is fixed for the polish.
    REQUIRE(d.m.var(vid(d.k)).value == 2.0);
    // Near x + y = -sqrt2: coordinate steps alone stop at the first touch.
    const double xy = d.m.var(vid(d.x)).value + d.m.var(vid(d.y)).value;
    REQUIRE(xy < -1.4);
}

TEST_CASE("NLP polish does not repeat a discrete assignment it already polished", "[nlp_polish]") {
    DiscModel d;
    ViolationManager vm(d.m);
    NlpPolishHook hook;
    // Only the cache can skip a call: a share above 1 never runs out, and no
    // deschedule spends a call's budget.
    hook.time_share = 2.0;
    hook.min_call_seconds = 3600.0;
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 1);
    // The same start again: no better than the one recorded, so skipped.
    const auto restart = [&d, &vm](double k) {
        d.m.var_mut(vid(d.x)).value = 0.0;
        d.m.var_mut(vid(d.y)).value = 0.0;
        d.m.var_mut(vid(d.k)).value = k;
        full_evaluate(d.m);
        vm.invalidate_cache();
    };
    restart(2.0);
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 1);
    // Another discrete assignment is a new key.
    restart(3.0);
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 2);
}

TEST_CASE("NLP polish forgets its cache when the objective bound rises (a new solve)",
          "[nlp_polish]") {
    DiscModel d;
    d.m.freeze();
    d.m.set_objective_bound(0.5);
    full_evaluate(d.m);
    ViolationManager vm(d.m);
    NlpPolishHook hook;
    hook.time_share = 2.0;
    hook.min_call_seconds = 3600.0;
    const auto restart = [&d, &vm] {
        d.m.var_mut(vid(d.x)).value = 0.0;
        d.m.var_mut(vid(d.y)).value = 0.0;
        full_evaluate(d.m);
        vm.invalidate_cache();
    };
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 1);
    restart();
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 1);
    // A pool restart resets the bound: the same start is polished again.
    d.m.set_objective_bound(std::numeric_limits<double>::infinity());
    restart();
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 2);
}

TEST_CASE("NLP polish runs at a point within the solve's own feasibility tolerance",
          "[nlp_polish]") {
    // x^2 + y^2 = 1.00025: violated by 2.5e-4, feasible at a 1e-3 tolerance.
    DiscModel d;
    d.m.var_mut(vid(d.x)).value = 0.7072;
    d.m.var_mut(vid(d.y)).value = 0.7072;
    full_evaluate(d.m);
    ViolationManager vm(d.m);
    REQUIRE(vm.max_real_violation() > kDefaultFeasibilityTolerance);
    REQUIRE(vm.max_real_violation() < 1e-3);
    NlpPolishHook hook;
    hook.min_call_seconds = 3600.0;
    hook.feasibility_tolerance = 1e-3;
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 1);
    REQUIRE(vm.max_real_violation() <= 1e-3);
}

TEST_CASE("NLP polish stops at its deadline keeping the start", "[nlp_polish]") {
    // No time share and no minimum per call: the deadline is the call's
    // start, so the descent takes no step.
    DiscModel d;
    ViolationManager vm(d.m);
    NlpPolishHook hook;
    hook.time_share = 0.0;
    hook.min_call_seconds = 0.0;
    hook.max_sweeps = 0;
    hook.solve(d.m, vm);
    REQUIRE(hook.polish_runs == 1);
    REQUIRE(hook.polish_improvements == 0);
    REQUIRE(d.m.var(vid(d.x)).value == 0.0);
    REQUIRE(d.m.var(vid(d.y)).value == 0.0);
}
