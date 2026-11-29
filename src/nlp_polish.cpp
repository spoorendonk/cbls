#include "cbls/nlp_polish.h"

#include "cbls/dag_ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cbls {

namespace {

// Rows within this of their bound are active in the projection.
constexpr double kActiveTol = 1e-5;

double wall_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double child_value(const Model& m, const ChildRef& c) {
    return c.is_var ? m.var(c.id).value : m.node_value(c.id);
}

// One real row the Float columns reach, as a signed residual: <= 0 feasible
// for an inequality, == 0 for an equality.
struct Row {
    int32_t cid;
    bool eq;
};

class Polisher {
public:
    // `tol` is the search's feasibility tolerance (#474 review).
    Polisher(Model& model, double deadline, StopRef stop, double tol)
        : m_(model), deadline_(deadline), stop_(stop), tol_(tol) {}

    // Past the call's deadline, or the search's stop raised: every loop polls it.
    [[nodiscard]] bool expired() const { return stop_.requested() || wall_now() > deadline_; }

    // Columns and rows; false when the polish should not run.
    bool setup(int max_free) {
        col_of_.assign(m_.num_vars(), -1);
        for (const auto& v : m_.variables()) {
            if (v.type == VarType::Float && v.ub - v.lb > 1e-12) {
                col_of_[static_cast<size_t>(v.id)] = static_cast<int32_t>(cols_.size());
                cols_.push_back(v.id);
            }
        }
        if (cols_.empty() || static_cast<int>(cols_.size()) > max_free) {
            return false;
        }
        const auto& cids = m_.constraint_ids();
        const int32_t obj_ci = m_.objective_constraint_idx();
        std::vector<char> seen(cids.size(), 0);
        for (const int32_t vid : cols_) {
            for (const int32_t ci : m_.constraints_of_var(vid)) {
                if (ci == obj_ci || seen[static_cast<size_t>(ci)] != 0) {
                    continue;
                }
                seen[static_cast<size_t>(ci)] = 1;
                const int32_t cid = cids[static_cast<size_t>(ci)];
                const NodeOp op = m_.node(cid).op;
                if (op == NodeOp::Neq) {
                    neq_.push_back(cid);
                    continue;
                }
                rows_.push_back(Row{cid, op == NodeOp::Eq});
            }
        }
        return true;
    }

    [[nodiscard]] double residual(const Row& r) const {
        if (r.eq) {
            const auto ch = m_.children(m_.node(r.cid));
            return child_value(m_, ch[0]) - child_value(m_, ch[1]);
        }
        return m_.node_value(r.cid);
    }

    // Gradient of the residual over the free columns, dense.
    void gradient(const Row& r, std::vector<double>& out) {
        out.assign(cols_.size(), 0.0);
        if (!r.eq) {
            add_partials(r.cid, false, 1.0, out);
            return;
        }
        const auto ch = m_.children(m_.node(r.cid));
        add_partials(ch[0].id, ch[0].is_var, 1.0, out);
        add_partials(ch[1].id, ch[1].is_var, -1.0, out);
    }

    void objective_gradient(std::vector<double>& out) {
        out.assign(cols_.size(), 0.0);
        add_partials(m_.objective_id(), false, 1.0, out);
    }

    [[nodiscard]] double objective() const { return m_.node_value(m_.objective_id()); }
    [[nodiscard]] const Model& model() const { return m_; }
    [[nodiscard]] size_t n() const { return cols_.size(); }
    [[nodiscard]] const std::vector<int32_t>& cols() const { return cols_; }
    [[nodiscard]] const std::vector<Row>& rows() const { return rows_; }

    void values(std::vector<double>& x) const {
        x.resize(cols_.size());
        for (size_t j = 0; j < cols_.size(); ++j) {
            x[j] = m_.var(cols_[j]).value;
        }
    }

    void assign(const std::vector<double>& x) {
        for (size_t j = 0; j < cols_.size(); ++j) {
            const Variable& v = m_.var(cols_[j]);
            m_.var_mut(cols_[j]).value = std::clamp(x[j], v.lb, v.ub);
        }
        delta_evaluate(m_, cols_);
    }

    // Every row the Float columns reach is satisfied; the others do not move.
    [[nodiscard]] bool feasible() const {
        return std::all_of(rows_.begin(), rows_.end(), [this](const Row& r) {
            const double res = residual(r);
            return r.eq ? std::abs(res) <= tol_ : res <= tol_;
        });
    }

    // Which `Neq` rows the Float columns reach hold now (a Neq node's value is
    // its violation); restoration steps over the others and must not break
    // one that held (#474 review).
    void neq_state(std::vector<char>& held) const {
        held.resize(neq_.size());
        for (size_t i = 0; i < neq_.size(); ++i) {
            held[i] = m_.node_value(neq_[i]) <= tol_ ? 1 : 0;
        }
    }

    [[nodiscard]] bool neq_kept(const std::vector<char>& held) const {
        for (size_t i = 0; i < neq_.size(); ++i) {
            if (held[i] != 0 && !(m_.node_value(neq_[i]) <= tol_)) {
                return false;
            }
        }
        return true;
    }

    // Gauss-Newton minimum-norm steps on the violated rows (and every
    // equality off zero) until feasible; true if it got there.
    bool restore(int max_steps, int max_rows) {
        std::vector<double> x;
        std::vector<double> step;
        for (int it = 0; it < max_steps; ++it) {
            if (feasible()) {
                return true;
            }
            if (expired()) {
                break;
            }
            const Linearised lin = linearise(max_rows);
            if (lin == Linearised::kFailed) {
                return false;
            }
            if (lin == Linearised::kEmpty) {
                return feasible();
            }
            if (!min_norm(jac_, rhs_, step)) {
                return false;
            }
            values(x);
            for (size_t j = 0; j < x.size(); ++j) {
                x[j] += step[j];
            }
            assign(x);
        }
        return feasible();
    }

    // One Gauss-Newton step's system in jac_/rhs_: a row per violated
    // inequality (aimed half a tolerance inside) and per equality off zero.
    // Failed on a NaN or non-finitely violated residual, or more than `max_rows`
    // rows; an inequality at -inf (an absent bound, `x <= +inf`) holds.
    enum class Linearised : uint8_t { kFailed, kEmpty, kBuilt };
    Linearised linearise(int max_rows) {
        jac_.clear();
        rhs_.clear();
        for (const Row& r : rows_) {
            const double res = residual(r);
            if (std::isnan(res) || (r.eq ? std::isinf(res) : res > 0.0 && std::isinf(res))) {
                return Linearised::kFailed;
            }
            const bool off = r.eq ? std::abs(res) > 0.1 * tol_ : res > 0.0;
            if (!off) {
                continue;
            }
            if (static_cast<int>(rhs_.size()) >= max_rows) {
                return Linearised::kFailed;
            }
            gradient(r, grad_);
            jac_.push_back(grad_);
            rhs_.push_back(r.eq ? -res : -res - (0.5 * tol_));
        }
        return rhs_.empty() ? Linearised::kEmpty : Linearised::kBuilt;
    }

    // step = J^T (J J^T + mu I)^{-1} c: the minimum-norm solution of J step = c.
    static bool min_norm(const std::vector<std::vector<double>>& jac, const std::vector<double>& c,
                         std::vector<double>& step) {
        const size_t k = jac.size();
        const size_t n = k == 0 ? 0 : jac[0].size();
        std::vector<double> mat(k * k, 0.0);
        double max_diag = 0.0;
        for (size_t a = 0; a < k; ++a) {
            for (size_t b = 0; b <= a; ++b) {
                double s = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    s += jac[a][j] * jac[b][j];
                }
                mat[(a * k) + b] = s;
                mat[(b * k) + a] = s;
            }
            max_diag = std::max(max_diag, mat[(a * k) + a]);
        }
        if (!(max_diag > 0.0) || !std::isfinite(max_diag)) {
            return false;
        }
        std::vector<double> y;
        if (!cholesky_solve(mat, k, 1e-10 * max_diag, c, y)) {
            return false;
        }
        step.assign(n, 0.0);
        for (size_t a = 0; a < k; ++a) {
            for (size_t j = 0; j < n; ++j) {
                step[j] += jac[a][j] * y[a];
            }
        }
        return std::all_of(step.begin(), step.end(), [](double s) { return std::isfinite(s); });
    }

    // Solves (mat + mu I) y = b by Cholesky; mat is k x k, symmetric, copied.
    static bool cholesky_solve(std::vector<double> mat, size_t k, double mu,
                               const std::vector<double>& b, std::vector<double>& y) {
        for (size_t i = 0; i < k; ++i) {
            mat[(i * k) + i] += mu;
        }
        for (size_t j = 0; j < k; ++j) {
            double d = mat[(j * k) + j];
            for (size_t p = 0; p < j; ++p) {
                d -= mat[(j * k) + p] * mat[(j * k) + p];
            }
            if (!(d > 0.0)) {
                return false;
            }
            d = std::sqrt(d);
            mat[(j * k) + j] = d;
            for (size_t i = j + 1; i < k; ++i) {
                double s = mat[(i * k) + j];
                for (size_t p = 0; p < j; ++p) {
                    s -= mat[(i * k) + p] * mat[(j * k) + p];
                }
                mat[(i * k) + j] = s / d;
            }
        }
        y = b;
        for (size_t i = 0; i < k; ++i) {
            double s = y[i];
            for (size_t p = 0; p < i; ++p) {
                s -= mat[(i * k) + p] * y[p];
            }
            y[i] = s / mat[(i * k) + i];
        }
        for (size_t ii = k; ii-- > 0;) {
            double s = y[ii];
            for (size_t p = ii + 1; p < k; ++p) {
                s -= mat[(p * k) + ii] * y[p];
            }
            y[ii] = s / mat[(ii * k) + ii];
        }
        return true;
    }

private:
    void add_partials(int32_t id, bool is_var, double sign, std::vector<double>& out) {
        if (is_var) {
            const int32_t col = col_of_[static_cast<size_t>(id)];
            if (col >= 0) {
                out[static_cast<size_t>(col)] += sign;
            }
            return;
        }
        if (m_.node(id).op == NodeOp::Const) {
            return;
        }
        compute_partials_sparse(m_, id, sparse_);
        for (const auto& [vid, p] : sparse_) {
            const int32_t col = col_of_[static_cast<size_t>(vid)];
            if (col >= 0) {
                out[static_cast<size_t>(col)] += sign * p;
            }
        }
    }

    Model& m_;
    double deadline_;
    StopRef stop_;
    double tol_;
    std::vector<int32_t> col_of_;
    std::vector<int32_t> cols_;
    std::vector<Row> rows_;
    std::vector<int32_t> neq_;
    std::vector<std::pair<int32_t, double>> sparse_;
    std::vector<std::vector<double>> jac_;
    std::vector<double> rhs_;
    std::vector<double> grad_;
};

void hash_mix(uint64_t& h, uint64_t bits) {
    h ^= bits + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    h *= 1099511628211ULL;
}

// Bool/Int by value, List/Set by their elements (#474 review: a value-only
// hash let two routes share a key). A Set's stored order is mixed in too, so
// one set in two orders only costs a repeat polish.
uint64_t discrete_hash(const Model& model) {
    uint64_t h = 1469598103934665603ULL;
    for (const auto& v : model.variables()) {
        if (v.type == VarType::Float) {
            continue;
        }
        if (v.type == VarType::List || v.type == VarType::Set) {
            hash_mix(h, v.elements.size());
            for (const int32_t e : v.elements) {
                hash_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(e)));
            }
            continue;
        }
        hash_mix(h, static_cast<uint64_t>(static_cast<int64_t>(std::llround(v.value))));
    }
    return h;
}

// Every equality and each inequality within kActiveTol of its bound, with
// every row's residual in `res`.
void active_rows(const Polisher& p, std::vector<double>& res, std::vector<int>& active) {
    res.resize(p.rows().size());
    for (size_t i = 0; i < p.rows().size(); ++i) {
        res[i] = p.residual(p.rows()[i]);
        if (p.rows()[i].eq || res[i] > -kActiveTol) {
            active.push_back(static_cast<int>(i));
        }
    }
}

// The active rows' gradients over the free columns (fixed ones zeroed), less
// any row left with no free column; `which` names each kept row.
void masked_rows(const std::vector<std::vector<double>>& grads, const std::vector<int>& active,
                 const std::vector<char>& fixed, std::vector<std::vector<double>>& a,
                 std::vector<int>& which) {
    a.clear();
    which.clear();
    for (const int i : active) {
        std::vector<double> row = grads[static_cast<size_t>(i)];
        double nrm = 0.0;
        for (size_t j = 0; j < row.size(); ++j) {
            if (fixed[j] != 0) {
                row[j] = 0.0;
            }
            nrm += row[j] * row[j];
        }
        if (nrm > 1e-24) {
            a.push_back(std::move(row));
            which.push_back(i);
        }
    }
}

// lambda = (A A^T + mu I)^{-1} A g; empty for no rows, false if singular.
bool multipliers(const std::vector<std::vector<double>>& a, const std::vector<double>& g,
                 std::vector<double>& lambda) {
    lambda.clear();
    if (a.empty()) {
        return true;
    }
    const size_t k = a.size();
    std::vector<double> ag(k, 0.0);
    std::vector<double> mat(k * k, 0.0);
    double max_diag = 0.0;
    for (size_t r = 0; r < k; ++r) {
        for (size_t j = 0; j < g.size(); ++j) {
            ag[r] += a[r][j] * g[j];
        }
        for (size_t s = 0; s <= r; ++s) {
            double v = 0.0;
            for (size_t j = 0; j < g.size(); ++j) {
                v += a[r][j] * a[s][j];
            }
            mat[(r * k) + s] = v;
            mat[(s * k) + r] = v;
        }
        max_diag = std::max(max_diag, mat[(r * k) + r]);
    }
    return Polisher::cholesky_solve(mat, k, 1e-10 * max_diag, ag, lambda);
}

// Moves the inequalities whose multiplier is positive at a satisfied point
// (-g would leave them, so they do not bind) out of `which`; true if any.
bool drop_nonbinding(const Polisher& p, const std::vector<double>& res,
                     const std::vector<double>& lambda, const std::vector<int>& which,
                     std::vector<int>& keep) {
    keep.clear();
    bool dropped = false;
    for (size_t r = 0; r < which.size(); ++r) {
        const auto i = static_cast<size_t>(which[r]);
        if (!p.rows()[i].eq && lambda[r] > 0.0 && res[i] <= 0.0) {
            dropped = true;
            continue;
        }
        keep.push_back(which[r]);
    }
    return dropped;
}

// Fixes each free column at a bound `d` would cross; true if any.
bool fix_crossed_bounds(const Polisher& p, const std::vector<double>& x,
                        const std::vector<double>& d, std::vector<char>& fixed) {
    bool changed = false;
    for (size_t j = 0; j < x.size(); ++j) {
        if (fixed[j] != 0) {
            continue;
        }
        const Variable& v = p.model().var(p.cols()[j]);
        const double scale = 1e-9 * std::max(1.0, std::abs(x[j]));
        if ((d[j] < 0.0 && x[j] <= v.lb + scale) || (d[j] > 0.0 && x[j] >= v.ub - scale)) {
            fixed[j] = 1;
            changed = true;
        }
    }
    return changed;
}

// The projected steepest-descent direction on the active rows and bounds:
// d = -(g - A^T lambda), dropping inequalities whose multiplier says they do
// not bind and fixing columns at a bound d would cross, for at most six
// rounds. False if none.
bool projected_direction(Polisher& p, const std::vector<double>& x, const std::vector<double>& g,
                         int max_rows, std::vector<double>& d) {
    const size_t n = p.n();
    std::vector<double> res;
    std::vector<int> active;
    active_rows(p, res, active);
    if (static_cast<int>(active.size()) > max_rows) {
        return false;
    }
    std::vector<std::vector<double>> grads(p.rows().size());
    for (const int i : active) {
        p.gradient(p.rows()[static_cast<size_t>(i)], grads[static_cast<size_t>(i)]);
    }
    std::vector<char> fixed(n, 0);
    std::vector<std::vector<double>> a;
    std::vector<int> which;
    std::vector<int> keep;
    std::vector<double> gf;
    std::vector<double> lambda;
    for (int round = 0; round < 6; ++round) {
        // Each round is a dense O(rows^2 * cols) solve (#474 review).
        if (p.expired()) {
            return false;
        }
        masked_rows(grads, active, fixed, a, which);
        gf = g;
        for (size_t j = 0; j < n; ++j) {
            if (fixed[j] != 0) {
                gf[j] = 0.0;
            }
        }
        if (!multipliers(a, gf, lambda)) {
            return false;
        }
        d.assign(n, 0.0);
        for (size_t j = 0; j < n; ++j) {
            double v = gf[j];
            for (size_t r = 0; r < a.size(); ++r) {
                v -= a[r][j] * lambda[r];
            }
            d[j] = fixed[j] != 0 ? 0.0 : -v;
        }
        const bool dropped = drop_nonbinding(p, res, lambda, which, keep);
        const bool fixed_more = fix_crossed_bounds(p, x, d, fixed);
        if (!dropped && !fixed_more) {
            break;
        }
        active = keep;
    }
    double dn = 0.0;
    double gn = 0.0;
    for (size_t j = 0; j < n; ++j) {
        dn += d[j] * d[j];
        gn += g[j] * g[j];
    }
    return std::isfinite(dn) && dn > 1e-18 * (1.0 + gn);
}

struct StepLimits {
    int halvings;
    int restoration_steps;
    int rows;
};

// Backtracking along `d` from a step of `rel` relative to x's scale: each
// trial is restored onto the rows and kept on a strict objective decrease
// (rel doubles, to at most 10); a refusal puts x back and halves rel.
bool line_search(Polisher& p, StopRef stop, const StepLimits& lim, const std::vector<double>& x,
                 const std::vector<double>& d, double& rel, double& obj) {
    double dmax = 0.0;
    for (size_t j = 0; j < x.size(); ++j) {
        dmax = std::max(dmax, std::abs(d[j]) / std::max(1.0, std::abs(x[j])));
    }
    if (!(dmax > 0.0)) {
        return false;
    }
    std::vector<double> trial;
    for (int k = 0; k < lim.halvings; ++k) {
        if (stop.requested() || p.expired()) {
            return false;
        }
        const double t = rel / dmax;
        trial = x;
        for (size_t j = 0; j < x.size(); ++j) {
            trial[j] += t * d[j];
        }
        p.assign(trial);
        const bool ok = p.restore(lim.restoration_steps, lim.rows);
        const double now = p.objective();
        if (ok && std::isfinite(now) && now < obj - (1e-10 * std::max(1.0, std::abs(obj)))) {
            obj = now;
            rel = std::min(rel * 2.0, 10.0);
            return true;
        }
        p.assign(x);
        rel *= 0.5;
    }
    return false;
}

}  // namespace

bool NlpPolishHook::claim_polish(uint64_t discrete_key, double start) {
    const auto it = polished_.find(discrete_key);
    if (it != polished_.end() && start >= it->second - (1e-9 * std::max(1.0, std::abs(start)))) {
        return false;
    }
    if (polished_.size() > 100000) {
        polished_.clear();
    }
    polished_[discrete_key] = start;
    return true;
}

void NlpPolishHook::polish(Model& model, ViolationManager& vm, StopRef stop, double deadline) {
    if (model.objective_id() < 0 || vm.max_real_violation() > feasibility_tolerance) {
        return;
    }
    Polisher p(model, deadline, stop, feasibility_tolerance);
    if (!p.setup(max_free_vars)) {
        return;
    }
    const double start = p.objective();
    if (!std::isfinite(start)) {
        return;
    }
    if (!claim_polish(discrete_hash(model), start)) {
        return;
    }
    ++polish_runs;

    std::vector<double> x;
    std::vector<double> g;
    std::vector<double> d;
    std::vector<double> x0;
    p.values(x0);
    const StepLimits limits{max_step_halvings, max_restoration_steps, max_active_rows};
    double rel = 0.1;
    double obj = start;
    for (int iter = 0; iter < max_iterations; ++iter) {
        if (stop.requested() || p.expired()) {
            break;
        }
        p.values(x);
        p.objective_gradient(g);
        if (!projected_direction(p, x, g, max_active_rows, d) ||
            !line_search(p, stop, limits, x, d, rel, obj)) {
            break;
        }
    }
    // The rows-only test above can disagree with the search's at the margin.
    if (obj < start && vm.max_real_violation() > feasibility_tolerance) {
        p.assign(x0);
        obj = start;
    }
    if (obj < start) {
        ++polish_improvements;
    }
}

double NlpPolishHook::begin_call(double now) {
    if (first_call_ < 0.0) {
        first_call_ = now;
    }
    const double left = (time_share * (now - first_call_)) - spent_seconds_;
    if (left < 0.0) {
        return -1.0;
    }
    return now + std::max(left, min_call_seconds);
}

void NlpPolishHook::restore_point(Model& model, StopRef stop, double deadline) {
    Polisher p(model, deadline, stop, feasibility_tolerance);
    if (!p.setup(max_free_vars)) {
        return;
    }
    ++restore_runs;
    std::vector<double> x0;
    p.values(x0);
    std::vector<char> neq_held;
    p.neq_state(neq_held);
    if (p.restore(max_restore_steps, max_restore_rows) && p.neq_kept(neq_held)) {
        ++restore_successes;
    } else {
        p.assign(x0);
    }
}

void NlpPolishHook::solve(Model& model, ViolationManager& vm,
                          const std::vector<int32_t>& last_changed_vars, StopRef stop) {
    // The bound only tightens within a solve; a rise is a new one (a pool
    // restart resets it), whose incumbent no longer holds what the cache
    // polished (inner_solver.h, #474 review).
    const double bound = model.objective_bound();
    if (bound > last_bound_) {
        polished_.clear();
    }
    last_bound_ = bound;
    const double now = wall_now();
    const double deadline = begin_call(now);
    if (vm.max_real_violation() > feasibility_tolerance) {
        if (!restore_infeasible) {
            // Only feasible batches call it, so the search's tolerance is looser
            // than `feasibility_tolerance`: run the descent the base hook would.
            if (!stop.requested()) {
                FloatIntensifyHook::solve(model, vm, last_changed_vars, stop);
            }
            return;
        }
        if (deadline >= 0.0 && !stop.requested()) {
            restore_point(model, stop, deadline);
            spent_seconds_ += wall_now() - now;
            std::vector<int32_t> regrounded;
            reground_drifted_sums(model, regrounded);
            vm.invalidate_cache();
        }
        return;
    }
    const int64_t before = polish_improvements;
    if (deadline >= 0.0) {
        polish(model, vm, stop, deadline);
        spent_seconds_ += wall_now() - now;
    }
    std::vector<int32_t> regrounded;
    reground_drifted_sums(model, regrounded);
    vm.invalidate_cache();
    if (polish_improvements == before && !stop.requested()) {
        FloatIntensifyHook::solve(model, vm, last_changed_vars, stop);
    }
}

}  // namespace cbls
