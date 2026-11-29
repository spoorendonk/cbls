#pragma once

#include "inner_solver.h"

#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace cbls {

// Opt-in NLP polish (#453, landed #474): with every discrete variable fixed, a
// projected-gradient descent of the objective over the Float variables on the
// active real rows (equalities and near-tight inequalities), each trial step
// pulled back onto those rows by Gauss-Newton minimum-norm restoration. A
// trial is kept only if it satisfies every row the Float columns reach and
// lowers the objective, and the whole polish is undone if the search's own
// test then disagrees, so a feasible point stays feasible. When the polish
// improves nothing, FloatIntensifyHook's descent runs.
//
// Dense linear algebra: skipped above `max_free_vars` Float columns or
// `max_active_rows` active rows. A discrete assignment already polished from
// a start at least as good is not polished again within a solve (a rise in
// the objective bound marks a new one). Rows here are the real rows the
// Float columns reach, `Neq` excepted: the search's final check holds the
// polish to those, and a restoration may not break one that held. The time
// share carries over between solves.
class NlpPolishHook : public FloatIntensifyHook {
public:
    // The solve's SearchConfig::feasibility_tolerance; the hook classifies
    // and accepts points with it (#474 review).
    double feasibility_tolerance = kDefaultFeasibilityTolerance;
    int max_iterations = 30;
    int max_free_vars = 2000;
    int max_active_rows = 600;
    int max_restoration_steps = 8;
    int max_step_halvings = 12;

    void solve(Model& model, ViolationManager& vm,
               const std::vector<int32_t>& last_changed_vars = {}, StopRef stop = {}) override;

    // Also called after infeasible batches: Gauss-Newton restoration of the
    // Float columns (discrete fixed) on the rows they reach, kept only if every
    // such row ends satisfied, else the point is put back. A violation left on
    // a row no Float column reaches is the discrete search's to repair. Off,
    // a point above `feasibility_tolerance` gets FloatIntensifyHook's descent.
    bool restore_infeasible = false;
    int max_restore_steps = 20;
    int max_restore_rows = 300;
    [[nodiscard]] bool wants_infeasible() const override { return restore_infeasible; }

    // Polish and restore together hold to `time_share` of the wall time since
    // the first call; a call gets the unspent share, at least
    // `min_call_seconds`, and stops at that deadline or the search's stop,
    // checked between dense steps, keeping accepted steps (#453).
    double time_share = 0.1;
    double min_call_seconds = 0.01;

    // Diagnostics: polishes run / improved, restorations run / succeeded.
    int64_t polish_runs = 0;
    int64_t polish_improvements = 0;
    int64_t restore_runs = 0;
    int64_t restore_successes = 0;

private:
    void polish(Model& model, ViolationManager& vm, StopRef stop, double deadline);
    void restore_point(Model& model, StopRef stop, double deadline);
    // The deadline for a call starting now, or a negative value to skip it.
    double begin_call(double now);
    // False if this discrete assignment was polished from a start at least as
    // good; else records `start` for it (the map is cleared past 100000).
    bool claim_polish(uint64_t discrete_key, double start);

    double first_call_ = -1.0;
    double spent_seconds_ = 0.0;
    double last_bound_ = -std::numeric_limits<double>::infinity();

    // Discrete-assignment hash -> best objective a polish started from.
    std::unordered_map<uint64_t, double> polished_;
};

}  // namespace cbls
