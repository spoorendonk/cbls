// Tests for the benchmark runners' search-configuration flags (#136).
//
// Every flag is parsed and also given a PROBE: two runs that differ only in
// that flag must produce different observables from the same seed. A flag
// accepted, recorded and then ignored by the engine makes an ablation that
// measures nothing.
//
// Every probe is wall-clock-free: `time_limit = 0` disables solve()'s clock, so
// each run is bounded by `max_iterations` alone and bit-reproducible per seed;
// a probe on elapsed time would be flaky, and so no evidence.

#include <array>
#include <benchmarks/common/search_config_flags.h>
#include <catch2/catch_test_macros.hpp>
#include <cbls/inner_solver.h>
#include <cbls/lns.h>
#include <cbls/model.h>
#include <cbls/move_generator.h>
#include <cbls/pool.h>
#include <cbls/search.h>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using cbls::LNS;
using cbls::Model;
using cbls::SearchConfig;
using cbls::SearchResult;
using cbls::TerminationReason;
using cbls::bench::SearchFlags;

namespace {

// What minlplib and uc-chped declare, which is what every test of the original
// nine flags runs under: their cell is pinned byte-for-byte by committed tables.
constexpr unsigned kScalar = cbls::bench::kScalarRunnerSearchFlags;
// What a List runner that supplies a cost declares (cbls_cvrp, #197).
constexpr unsigned kStructural = cbls::bench::kCommonSearchFlags |
                                 cbls::bench::kStructuralSearchFlags |
                                 cbls::bench::kNeighbourSearchFlags;

struct ParseOutcome {
    SearchFlags flags;
    std::vector<std::string> unmatched;
};

/// Drives `match_search_flag` over a command line exactly as a runner does:
/// through an ArgCursor, with anything it does not match falling through to
/// what would be the runner's unknown-option branch.
ParseOutcome parse(const std::vector<std::string>& args) {
    std::vector<std::string> storage;
    storage.emplace_back("cbls_probe");  // argv[0]; the cursor advances past it
    storage.insert(storage.end(), args.begin(), args.end());
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (auto& a : storage) {
        argv.push_back(a.data());
    }

    ParseOutcome out;
    cbls::bench::ArgCursor cursor(static_cast<int>(argv.size()), argv.data());
    while (cursor.advance()) {
        const std::string s = cursor.arg();
        if (!cbls::bench::match_search_flag(cursor, s, out.flags)) {
            out.unmatched.push_back(s);
        }
    }
    return out;
}

/// Unsatisfiable and objective-bearing: 8 variables capped at 10 cannot sum to
/// 2500, and the objective keeps the pure-feasibility break from ending the run.
/// So no batch ever improves, every batch is stagnant, and the diversification
/// machinery the cadence flags govern is exercised on a fixed schedule rather
/// than on whatever the search happens to find.
///
/// Small on purpose. An LNS repair is a whole fj_nl_initialize pass and its cost
/// tracks the variable count hard -- measured here at ~24ms per repair on 8
/// variables against ~630ms on 50 -- and the cadence probes need tens of kicks.
void build_stagnant_model(Model& m) {
    std::vector<int32_t> vars;
    vars.reserve(8);
    for (int i = 0; i < 8; ++i) {
        vars.push_back(m.int_var(0, 10));
    }
    std::vector<int32_t> args(vars.begin(), vars.end());
    args.push_back(m.constant(-2500.0));
    m.add_constraint(m.abs_expr(m.sum(args)));
    m.minimize(m.sum(vars));
    m.close();
}

/// A continuous model with a real optimum the inner solver can descend to:
/// minimise x^2 + y^2 subject to x + y >= 1, whose optimum is (0.5, 0.5).
/// FeasibilityJump alone lands somewhere on the constraint; the
/// FloatIntensifyHook is what walks the pair down it.
void build_continuous_model(Model& m) {
    const int32_t x = m.float_var(0, 10);
    const int32_t y = m.float_var(0, 10);
    const int32_t one = m.constant(1.0);
    const int32_t neg1 = m.constant(-1.0);
    const int32_t two = m.constant(2.0);
    m.add_constraint(m.sum({one, m.prod(neg1, x), m.prod(neg1, y)}));  // 1 - x - y <= 0
    m.minimize(m.sum({m.pow_expr(x, two), m.pow_expr(y, two)}));
    m.close();
}

/// `exp(x) <= 0.5` over an integer `x` in [0, 3]: no row is affine, so only the
/// DAG rows (#424) see that the root box is empty.
void build_exp_refuted_model(Model& m) {
    const int32_t x = m.int_var(0, 3);
    m.add_constraint(m.leq(m.exp_expr(x), m.constant(0.5)));
    m.close();
}

/// Runs one arm exactly as a runner runs it: the flags are applied onto the
/// config and onto solve()'s arguments through the shared header, and nothing
/// else differs between two calls. `batch_iterations` is a test knob rather than
/// a flag -- it sets how often the loop reaches a batch boundary, which is where
/// every cadence decision is taken.
SearchResult run_arm(Model& model, const SearchFlags& flags, int64_t batch_iterations, LNS& lns) {
    SearchConfig cfg;
    cfg.batch_iterations = batch_iterations;
    cbls::bench::apply_search_flags(flags, cfg);
    const std::shared_ptr<cbls::FloatIntensifyHook> hook =
        cbls::bench::make_float_hook(flags, cfg.feasibility_tolerance);
    // A budget that cannot run out (a share above 1, an hour per call), so a
    // deschedule cannot starve the NLP probes (#474 review); the hook's time
    // cap is not what they test.
    if (auto* nlp = dynamic_cast<cbls::NlpPolishHook*>(hook.get())) {
        nlp->time_share = 2.0;
        nlp->min_call_seconds = 3600.0;
    }
    return cbls::solve(model, cbls::bench::time_limit_argument(flags, 0.0), /*seed=*/42,
                       cbls::bench::hook_argument(flags, *hook),
                       cbls::bench::lns_argument(flags, lns),
                       cbls::bench::lns_interval_argument(flags), nullptr, cfg);
}

SearchResult run_arm(Model& model, const SearchFlags& flags, int64_t batch_iterations) {
    LNS lns(0.3);
    return run_arm(model, flags, batch_iterations, lns);
}

/// Builds a fresh model per arm: solve() mutates the model (assignment, and the
/// objective bound it folds in), so two arms must never share one.
SearchResult probe(const std::vector<std::string>& args, void (*build)(Model&),
                   int64_t batch_iterations) {
    const ParseOutcome parsed = parse(args);
    REQUIRE(parsed.unmatched.empty());
    std::string error;
    REQUIRE(
        cbls::bench::validate_search_flags(parsed.flags, kScalar, /*time_limit_set=*/false, error));
    Model m;
    build(m);
    return run_arm(m, parsed.flags, batch_iterations);
}

/// A tiny capacitated routing model on Lists only -- three routes partitioning
/// ten customers, at most four per route, minimising Euclidean route length
/// from a depot at the origin. FJ has nothing to jump on it, so it is what the
/// structural flags are read on (#198), and what cbls_cvrp's models look like.
struct RoutingFixture {
    static constexpr int kCustomers = 10;
    std::vector<double> x;
    std::vector<double> y;

    RoutingFixture() {
        for (int i = 0; i < kCustomers; ++i) {
            // Two rings, so nearest neighbours are not simply index order.
            const double r = (i % 2 == 0) ? 10.0 : 25.0;
            const double a = 0.7 * i;
            x.push_back(r * std::cos(a));
            y.push_back(r * std::sin(a));
        }
    }
    [[nodiscard]] double cost(int a, int b) const { return std::hypot(x[a] - x[b], y[a] - y[b]); }
    [[nodiscard]] double depot(int e) const { return std::hypot(x[e], y[e]); }

    void build(Model& m) const {
        std::vector<int32_t> routes;
        std::vector<int32_t> lengths;
        for (int r = 0; r < 3; ++r) {
            const int32_t route = m.list_var(kCustomers, 0, kCustomers, cbls::ListInit::Empty);
            routes.push_back(route);
            m.add_constraint(
                m.sum({m.lambda_sum(route, [](int) { return 1.0; }), m.constant(-4.0)}));
            lengths.push_back(m.pair_lambda_sum(
                route, [this](int a, int b) { return cost(a, b); },
                [this](int e) { return depot(e); }, [this](int e) { return depot(e); }));
        }
        m.add_list_partition(routes, cbls::Cover::Exact);
        m.minimize(m.sum(lengths));
        m.close();
    }
};

/// The structural counterpart of probe(): validated under the List runner's
/// families, with `--neighbours` resolved against the fixture's cost exactly as
/// a runner would resolve it against its instance's.
SearchResult structural_probe(const std::vector<std::string>& args) {
    const ParseOutcome parsed = parse(args);
    REQUIRE(parsed.unmatched.empty());
    std::string error;
    REQUIRE(cbls::bench::validate_search_flags(parsed.flags, kStructural, false, error));
    const RoutingFixture fx;
    Model m;
    fx.build(m);
    LNS lns(0.3);
    SearchConfig cfg;
    cfg.batch_iterations = 20;
    cbls::bench::apply_search_flags(parsed.flags, cfg);
    REQUIRE(cbls::bench::validate_neighbours(parsed.flags, RoutingFixture::kCustomers, error));
    cfg.structural_neighbours = cbls::bench::neighbours_argument(
        parsed.flags, RoutingFixture::kCustomers, [&fx](int a, int b) { return fx.cost(a, b); });
    return cbls::solve(m, cbls::bench::time_limit_argument(parsed.flags, 0.0), /*seed=*/42,
                       /*hook=*/nullptr, cbls::bench::lns_argument(parsed.flags, lns),
                       cbls::bench::lns_interval_argument(parsed.flags), nullptr, cfg);
}

}  // namespace

// ---------------------------------------------------------------------------
// Parse, validate, record
// ---------------------------------------------------------------------------

TEST_CASE("search flags default to the engine's own configuration", "[bench][flags]") {
    const SearchFlags f;
    const SearchConfig engine;
    REQUIRE(f.lns_interval == engine.lns_interval);
    REQUIRE(f.compound_moves == engine.use_compound_moves);
    REQUIRE(f.novelty_prob == engine.novelty_jump_probability);
    REQUIRE(f.unproductive_iters == engine.unproductive_iterations);
    REQUIRE(f.perturbation_period == engine.perturbation_period);
    REQUIRE(f.max_iterations == engine.max_iterations);
    REQUIRE(f.fpr_prob == engine.fpr_batch_probability);
    REQUIRE(f.lns_repair_fpr == engine.lns_repair_fpr);
    REQUIRE(f.fpr_dag_prop == engine.fpr_dag_propagation);
    REQUIRE(f.diversify_workers == engine.diversify_workers);
    REQUIRE_FALSE(f.nlp_polish);
    REQUIRE_FALSE(f.nlp_restore);
    REQUIRE(f.float_jitter == engine.float_start_jitter);
    REQUIRE(f.float_hook);
    REQUIRE(f.lns);
    REQUIRE_FALSE(f.no_time_limit);
    REQUIRE(cbls::bench::first_non_default_search_flag(f) == nullptr);
}

TEST_CASE("every search flag sets the field it claims", "[bench][flags]") {
    // Every flag at once, and a combination that is actually runnable: the
    // no-effect pairs (--no-lns with --lns-interval or --lns-repair-fpr,
    // --novelty-prob without --compound-moves) are refused by
    // validate_search_flags, so --no-lns is checked on its own below rather
    // than folded in here.
    const ParseOutcome parsed = parse({"--no-float-hook",
                                       "--lns-interval",
                                       "7",
                                       "--compound-moves",
                                       "--novelty-prob",
                                       "0.25",
                                       "--unproductive-iters",
                                       "0",
                                       "--perturbation-period",
                                       "9",
                                       "--max-iterations",
                                       "1234",
                                       "--no-time-limit",
                                       "--fpr-prob",
                                       "0.75",
                                       "--lns-repair-fpr",
                                       "--fpr-dag-prop",
                                       "--diversify-workers",
                                       "--float-jitter",
                                       "0.5"});
    REQUIRE(parsed.unmatched.empty());
    std::string error;
    REQUIRE(
        cbls::bench::validate_search_flags(parsed.flags, kScalar, /*time_limit_set=*/false, error));
    const SearchFlags& f = parsed.flags;
    REQUIRE_FALSE(f.float_hook);
    REQUIRE(f.lns);
    REQUIRE(f.lns_interval == 7);
    REQUIRE(f.compound_moves);
    REQUIRE(f.novelty_prob == 0.25);
    REQUIRE(f.unproductive_iters == 0);
    REQUIRE(f.perturbation_period == 9);
    REQUIRE(f.max_iterations == 1234);
    REQUIRE(f.no_time_limit);
    REQUIRE(f.fpr_prob == 0.75);
    REQUIRE(f.lns_repair_fpr);
    REQUIRE(f.fpr_dag_prop);
    REQUIRE(f.diversify_workers);
    REQUIRE(f.float_jitter == 0.5);

    // ...and that those land on the objects solve() is actually handed.
    SearchConfig cfg;
    cbls::bench::apply_search_flags(f, cfg);
    REQUIRE(cfg.use_compound_moves);
    REQUIRE(cfg.novelty_jump_probability == 0.25);
    REQUIRE(cfg.unproductive_iterations == 0);
    REQUIRE(cfg.perturbation_period == 9);
    REQUIRE(cfg.max_iterations == 1234);
    REQUIRE(cfg.fpr_batch_probability == 0.75);
    REQUIRE(cfg.lns_repair_fpr);
    REQUIRE(cfg.fpr_dag_propagation);
    REQUIRE(cfg.diversify_workers);
    REQUIRE(cfg.float_start_jitter == 0.5);

    cbls::FloatIntensifyHook hook;
    LNS lns(0.3);
    REQUIRE(cbls::bench::hook_argument(f, hook) == nullptr);
    REQUIRE(cbls::bench::lns_argument(f, lns) == &lns);
    REQUIRE(cbls::bench::lns_interval_argument(f) == 7);
    REQUIRE(cbls::bench::time_limit_argument(f, 60.0) == 0.0);

    // The one flag the line above cannot carry.
    const SearchFlags no_lns = parse({"--no-lns"}).flags;
    REQUIRE_FALSE(no_lns.lns);
    REQUIRE(cbls::bench::lns_argument(no_lns, lns) == nullptr);
}

TEST_CASE("a problem hook survives --no-float-hook", "[bench][flags]") {
    cbls::FloatIntensifyHook float_hook;
    cbls::FloatIntensifyHook problem_hook;
    const SearchFlags on = parse({}).flags;
    const SearchFlags off = parse({"--no-float-hook"}).flags;
    REQUIRE(cbls::bench::hook_argument(off, float_hook, &problem_hook) == &problem_hook);
    REQUIRE(cbls::bench::hook_argument(on, float_hook, &problem_hook) == &problem_hook);
    REQUIRE(cbls::bench::hook_argument(on, float_hook, nullptr) == &float_hook);
    REQUIRE(cbls::bench::hook_argument(off, float_hook, nullptr) == nullptr);
}

TEST_CASE("the on/off pairs are order-independent", "[bench][flags]") {
    REQUIRE(parse({"--compound-moves"}).flags.compound_moves);
    REQUIRE_FALSE(parse({"--no-compound-moves"}).flags.compound_moves);
    // Last one wins, which is what lets a wrapper script append an override.
    REQUIRE_FALSE(parse({"--compound-moves", "--no-compound-moves"}).flags.compound_moves);
    REQUIRE(parse({"--no-compound-moves", "--compound-moves"}).flags.compound_moves);
}

TEST_CASE("a value flag with no value falls through to the unknown-option path", "[bench][flags]") {
    // The ArgCursor rule (benchmarks/common/runner_args.h): a trailing value
    // flag neither reads past argv's end nor silently keeps the default, which
    // a published table would then carry. It reaches the runner's
    // unknown-option branch, which reports and exits 2.
    for (const char* flag : {"--lns-interval", "--novelty-prob", "--unproductive-iters",
                             "--perturbation-period", "--max-iterations", "--fpr-prob"}) {
        const ParseOutcome parsed = parse({flag});
        REQUIRE(parsed.unmatched == std::vector<std::string>{flag});
        REQUIRE(cbls::bench::first_non_default_search_flag(parsed.flags) == nullptr);
    }
}

TEST_CASE("an unrelated argument is left for the runner", "[bench][flags]") {
    const ParseOutcome parsed = parse({"--seed", "3", "--no-lns", "instances/dir"});
    REQUIRE_FALSE(parsed.flags.lns);
    REQUIRE(parsed.unmatched == std::vector<std::string>{"--seed", "3", "instances/dir"});
}

TEST_CASE("the search config cell is canonical and deterministic", "[bench][flags]") {
    REQUIRE(cbls::bench::search_config_string(SearchFlags{}, kScalar) ==
            "float_hook=on;lns=on;lns_interval=3;compound_moves=on;novelty_prob=0.5;"
            "unproductive_iters=300;perturbation_period=100;max_iterations=0;time_limit=on");

    const SearchFlags f =
        parse({"--no-float-hook", "--lns-interval", "7", "--compound-moves", "--novelty-prob",
               "0.25", "--unproductive-iters", "0", "--perturbation-period", "9",
               "--max-iterations", "1234", "--no-time-limit"})
            .flags;
    const std::string cell = cbls::bench::search_config_string(f, kScalar);
    REQUIRE(cell ==
            "float_hook=off;lns=on;lns_interval=7;compound_moves=on;novelty_prob=0.25;"
            "unproductive_iters=0;perturbation_period=9;max_iterations=1234;time_limit=off");
    // No comma, or the cell would shift every column after it in a CSV that
    // does not quote (both runners' writers do not).
    REQUIRE(cell.find(',') == std::string::npos);
    // Same flags in a different order are the same arm, so the cell must be the
    // same string: a results file is meant to be grouped by this column.
    REQUIRE(cbls::bench::search_config_string(
                parse({"--max-iterations", "1234", "--no-time-limit", "--perturbation-period", "9",
                       "--unproductive-iters", "0", "--novelty-prob", "0.25", "--compound-moves",
                       "--lns-interval", "7", "--no-float-hook"})
                    .flags,
                kScalar) == cell);
}

TEST_CASE("one run cannot be recorded under two different cells", "[bench][flags]") {
    // The cell is meant to be a census of RUNS, and the engine short-circuits
    // twice: it tests the LNS pointer before the interval, and the compound
    // switch before the probability. So `--no-lns --lns-interval 5` IS
    // `--no-lns`, and would otherwise be stamped as a different arm. Refusing
    // the pair keeps the claim true -- and is the same no-effect rule the rho
    // rejection rests on.
    std::string error;
    REQUIRE_FALSE(cbls::bench::validate_search_flags(
        parse({"--no-lns", "--lns-interval", "5"}).flags, kScalar, false, error));
    REQUIRE(error.find("--lns-interval") != std::string::npos);
    REQUIRE_FALSE(cbls::bench::validate_search_flags(
        parse({"--no-compound-moves", "--novelty-prob", "0.25"}).flags, kScalar, false, error));
    REQUIRE(error.find("--novelty-prob") != std::string::npos);

    // Restating the default alongside the switch is not a no-effect flag; it is
    // a no-op, and nothing was asked for that the run does not do.
    REQUIRE(cbls::bench::validate_search_flags(parse({"--no-lns", "--lns-interval", "3"}).flags,
                                               kScalar, false, error));
    REQUIRE(cbls::bench::validate_search_flags(parse({"--novelty-prob", "0.5"}).flags, kScalar,
                                               false, error));
    // ...and each is fine in the combination the engine actually reads.
    REQUIRE(cbls::bench::validate_search_flags(parse({"--lns-interval", "5"}).flags, kScalar, false,
                                               error));
    REQUIRE(cbls::bench::validate_search_flags(
        parse({"--compound-moves", "--novelty-prob", "0.25"}).flags, kScalar, false, error));
}

TEST_CASE("the usage line documents exactly the recorded flags", "[bench][flags]") {
    // Both strings come from kSearchFlagSpecs, so this pins that they stay
    // generated from it rather than hand-maintained in parallel -- and that a
    // runner's line and cell carry exactly its declared families (#198).
    for (const unsigned families : {kScalar, kStructural}) {
        const std::string usage = cbls::bench::search_flags_usage(families);
        const std::string cell = cbls::bench::search_config_string(SearchFlags{}, families);
        for (const auto& spec : cbls::bench::kSearchFlagSpecs) {
            const bool declared = (spec.family & families) != 0;
            REQUIRE((usage.find(spec.usage) != std::string::npos) == declared);
            // An opt-in key is absent from the default cell: that is what keeps
            // the committed tables' cells byte-identical (#226).
            REQUIRE((cell.find(std::string(spec.key) + "=") != std::string::npos) ==
                    (declared && !spec.opt_in));
        }
    }
}

TEST_CASE("an opt-in flag is recorded only off its default (#226)", "[bench][flags]") {
    // The tie-break is on by default, so the cell records it only when the flag
    // turns it off.
    const std::string base = cbls::bench::search_config_string(SearchFlags{}, kScalar);
    REQUIRE(cbls::bench::search_config_string(parse({"--no-objective-tie-break"}).flags, kScalar) ==
            base + ";objective_tie_break=off");
    // It is a scalar flag: a List runner refuses it.
    std::string error;
    REQUIRE_FALSE(cbls::bench::validate_search_flags(parse({"--no-objective-tie-break"}).flags,
                                                     kStructural, false, error));
    REQUIRE(error.find("--no-objective-tie-break") != std::string::npos);
    // FPR batches are off by default (#430): recorded only when on.
    REQUIRE(cbls::bench::search_config_string(parse({"--fpr-prob", "0.25"}).flags, kScalar) ==
            base + ";fpr_prob=0.25");
    REQUIRE(cbls::bench::search_config_string(parse({"--fpr-prob", "0"}).flags, kScalar) == base);
    REQUIRE_FALSE(cbls::bench::validate_search_flags(parse({"--fpr-prob", "0.25"}).flags,
                                                     kStructural, false, error));
    REQUIRE(error.find("--fpr-prob") != std::string::npos);
    // The LNS repair's FPR dive is off by default (#432): recorded only when on.
    REQUIRE(cbls::bench::search_config_string(parse({"--lns-repair-fpr"}).flags, kScalar) ==
            base + ";lns_repair_fpr=on");
    REQUIRE_FALSE(cbls::bench::validate_search_flags(parse({"--lns-repair-fpr"}).flags, kStructural,
                                                     false, error));
    REQUIRE(error.find("--lns-repair-fpr") != std::string::npos);
    // DAG-row propagation in the FPR batch is off by default (#424): recorded
    // only when on, and only beside the --fpr-prob that makes it run.
    const SearchFlags dag = parse({"--fpr-prob", "0.25", "--fpr-dag-prop"}).flags;
    REQUIRE(cbls::bench::search_config_string(dag, kScalar) ==
            base + ";fpr_prob=0.25;fpr_dag_prop=on");
    REQUIRE_FALSE(cbls::bench::validate_search_flags(dag, kStructural, false, error));
    // Worker variants are off by default (#474): recorded only when on, and
    // refused where no portfolio runs.
    const SearchFlags diversify = parse({"--diversify-workers"}).flags;
    REQUIRE(cbls::bench::search_config_string(diversify, kScalar) ==
            base + ";diversify_workers=on");
    REQUIRE_FALSE(cbls::bench::validate_search_flags(diversify, kStructural, false, error));
    REQUIRE_FALSE(cbls::bench::validate_portfolio_search_flags(diversify, 1, error));
    REQUIRE(error.find("--diversify-workers") != std::string::npos);
    REQUIRE(cbls::bench::validate_portfolio_search_flags(diversify, 2, error));
    REQUIRE(cbls::bench::validate_portfolio_search_flags(SearchFlags{}, 1, error));
    // Workers 1 and 2 vary only the Novelty draw: dead without compound moves
    // or at --fpr-prob 1, so a portfolio no larger than them is refused.
    for (const std::vector<std::string>& dead :
         {std::vector<std::string>{"--diversify-workers", "--no-compound-moves"},
          std::vector<std::string>{"--diversify-workers", "--fpr-prob", "1"}}) {
        const SearchFlags f = parse(dead).flags;
        REQUIRE_FALSE(cbls::bench::validate_portfolio_search_flags(f, 3, error));
        REQUIRE(cbls::bench::validate_portfolio_search_flags(f, 4, error));
    }
    // The NLP hook (#474): recorded only when on, restore only beside polish,
    // and refused where no float hook runs or no wall clock may be read.
    const SearchFlags nlp = parse({"--nlp-polish", "--nlp-restore"}).flags;
    REQUIRE(cbls::bench::validate_search_flags(nlp, kScalar, false, error));
    REQUIRE(cbls::bench::search_config_string(nlp, kScalar) ==
            base + ";nlp_polish=on;nlp_restore=on");
    REQUIRE_FALSE(cbls::bench::validate_search_flags(nlp, kStructural, false, error));
    REQUIRE_FALSE(
        cbls::bench::validate_search_flags(parse({"--nlp-restore"}).flags, kScalar, false, error));
    REQUIRE(error == "--nlp-restore has no effect without --nlp-polish");
    REQUIRE_FALSE(cbls::bench::validate_search_flags(
        parse({"--nlp-polish", "--no-float-hook"}).flags, kScalar, false, error));
    REQUIRE(error.find("--no-float-hook") != std::string::npos);
    REQUIRE_FALSE(cbls::bench::validate_search_flags(
        parse({"--nlp-polish", "--no-time-limit", "--max-iterations", "10"}).flags, kScalar, false,
        error));
    REQUIRE(error.find("--no-time-limit") != std::string::npos);
    // Float start jitter is off by default (#474): recorded only when on.
    REQUIRE(cbls::bench::search_config_string(parse({"--float-jitter", "0.5"}).flags, kScalar) ==
            base + ";float_jitter=0.5");
    REQUIRE(cbls::bench::search_config_string(parse({"--float-jitter", "0"}).flags, kScalar) ==
            base);
    REQUIRE_FALSE(cbls::bench::validate_search_flags(parse({"--float-jitter", "0.5"}).flags,
                                                     kStructural, false, error));
    REQUIRE(error.find("--float-jitter") != std::string::npos);
}

TEST_CASE("a non-default arm is named for the published-table guard", "[bench][flags]") {
    // What keeps an ablation arm from regenerating a published comparison table
    // as a side effect. Every flag has to be visible to it, or one arm gets a
    // free pass.
    const std::vector<std::vector<std::string>> arms = {
        {"--no-float-hook"},
        {"--no-lns"},
        {"--lns-interval", "5"},
        {"--no-compound-moves"},
        {"--novelty-prob", "0.1"},
        {"--unproductive-iters", "0"},
        {"--perturbation-period", "7"},
        {"--max-iterations", "10"},
        {"--no-time-limit"},
        {"--structural-prob", "1"},
        {"--structural-selection", "violation_guided"},
        {"--structural-sample-size", "4"},
        {"--neighbours", "5"},
        {"--no-objective-tie-break"},
        {"--fpr-prob", "0.5"},
        {"--lns-repair-fpr"},
        {"--fpr-dag-prop"},
        {"--diversify-workers"},
        {"--nlp-polish"},
        {"--nlp-restore"},
        {"--float-jitter", "0.25"},
    };
    REQUIRE(arms.size() == cbls::bench::kSearchFlagCount);
    for (const auto& arm : arms) {
        const ParseOutcome parsed = parse(arm);
        REQUIRE(parsed.unmatched.empty());
        REQUIRE(cbls::bench::first_non_default_search_flag(parsed.flags) != nullptr);
    }
    // A flag restated at its default is not an arm.
    REQUIRE(cbls::bench::first_non_default_search_flag(parse({"--compound-moves"}).flags) ==
            nullptr);
    // A runner whose protocol pins a field away from the engine (uc-chped runs
    // compound moves off) judges arms against its own defaults: the engine's
    // default is then the arm, named in the direction it was asked for, and
    // restating the runner's value is not.
    SearchFlags off;
    off.compound_moves = false;
    REQUIRE(std::string(cbls::bench::first_non_default_search_flag(parse({}).flags, off)) ==
            "--compound-moves");
    REQUIRE(cbls::bench::first_non_default_search_flag(parse({"--no-compound-moves"}).flags, off) ==
            nullptr);
    REQUIRE(std::string(cbls::bench::first_non_default_search_flag(
                parse({"--no-compound-moves"}).flags)) == "--no-compound-moves");
    REQUIRE(cbls::bench::first_non_default_search_flag(parse({"--lns-interval", "3"}).flags) ==
            nullptr);
    // The policy `auto` resolves to is not an arm of its own (#203): without a
    // list that is first_improving, and with one the list is what is named.
    REQUIRE(cbls::bench::first_non_default_search_flag(
                parse({"--structural-selection", "first_improving"}).flags) == nullptr);
    REQUIRE(std::string(cbls::bench::first_non_default_search_flag(
                parse({"--structural-selection", "granular_best", "--neighbours", "5"}).flags)) ==
            "--neighbours");
    REQUIRE(std::string(cbls::bench::first_non_default_search_flag(
                parse({"--structural-selection", "first_improving", "--neighbours", "5"}).flags)) ==
            "--structural-selection");
}

TEST_CASE("validation rejects values the engine cannot use", "[bench][flags]") {
    std::string error;
    auto rejected = [&error](const std::vector<std::string>& args, bool time_limit_set = false) {
        return !cbls::bench::validate_search_flags(parse(args).flags, kScalar, time_limit_set,
                                                   error);
    };

    REQUIRE(rejected({"--lns-interval", "0"}));  // --no-lns is the one spelling for that arm
    REQUIRE(error.find("--lns-interval") != std::string::npos);
    REQUIRE(rejected({"--lns-interval", "-1"}));
    REQUIRE(rejected({"--lns-interval", "3000000000"}));  // wider than the engine's int field
    REQUIRE(rejected({"--novelty-prob", "1.5"}));
    REQUIRE(rejected({"--novelty-prob", "-0.1"}));
    REQUIRE(rejected({"--fpr-prob", "1.5"}));
    REQUIRE(error.find("--fpr-prob") != std::string::npos);
    REQUIRE(rejected({"--fpr-prob", "-0.1"}));
    REQUIRE(rejected({"--float-jitter", "1.5"}));
    REQUIRE(error.find("--float-jitter") != std::string::npos);
    REQUIRE(rejected({"--float-jitter", "-0.1"}));
    REQUIRE(rejected({"--float-jitter", "not-a-number"}));
    REQUIRE_FALSE(rejected({"--float-jitter", "1"}));
    // At 1 every batch is FPR: the Novelty draw is never reached.
    REQUIRE(rejected({"--fpr-prob", "1", "--novelty-prob", "0.25"}));
    REQUIRE(error.find("--novelty-prob") != std::string::npos);
    REQUIRE_FALSE(rejected({"--fpr-prob", "1"}));
    REQUIRE_FALSE(rejected({"--fpr-prob", "1", "--no-compound-moves"}));
    REQUIRE_FALSE(rejected({"--fpr-prob", "0.5", "--novelty-prob", "0.25"}));
    // Without an LNS there is no repair for the dive to run in.
    REQUIRE(rejected({"--no-lns", "--lns-repair-fpr"}));
    REQUIRE(error.find("--lns-repair-fpr") != std::string::npos);
    REQUIRE_FALSE(rejected({"--lns-repair-fpr"}));
    // Without FPR batches no propagator runs the DAG rows.
    REQUIRE(rejected({"--fpr-dag-prop"}));
    REQUIRE(error.find("--fpr-dag-prop") != std::string::npos);
    REQUIRE_FALSE(rejected({"--fpr-prob", "0.5", "--fpr-dag-prop"}));
    REQUIRE(rejected({"--perturbation-period", "0"}));
    REQUIRE(rejected({"--max-iterations", "-1"}));
    // --no-time-limit without an iteration budget is a run with no budget at
    // all, which returns instantly and would publish a table of empty results.
    REQUIRE(rejected({"--no-time-limit"}));
    REQUIRE(error.find("--max-iterations") != std::string::npos);
    REQUIRE(rejected({"--no-time-limit", "--max-iterations", "0"}));
    // ...and it contradicts an explicit wall clock.
    REQUIRE(rejected({"--no-time-limit", "--max-iterations", "10"}, /*time_limit_set=*/true));

    REQUIRE(cbls::bench::validate_search_flags(SearchFlags{}, kScalar, false, error));
    REQUIRE(cbls::bench::validate_search_flags(
        parse({"--no-time-limit", "--max-iterations", "10"}).flags, kScalar, false, error));
}

TEST_CASE("a non-number double is rejected rather than defaulted", "[bench][flags]") {
    // The shared reporting policy: parse_double reports the bad token and
    // returns NaN, and the guard is what turns it into an exit. NaN must fail
    // the range check rather than pass it, or a typo would silently keep the
    // default. (The integer half of the policy calls std::exit inside
    // parse_int64 and so is pinned by the runners' driver tests instead.)
    const ParseOutcome parsed = parse({"--novelty-prob", "not-a-number"});
    REQUIRE(parsed.unmatched.empty());
    std::string error;
    REQUIRE_FALSE(cbls::bench::validate_search_flags(parsed.flags, kScalar, false, error));
    REQUIRE(error.find("--novelty-prob") != std::string::npos);
}

TEST_CASE("the --unproductive-iters flag takes zero on purpose", "[bench][flags]") {
    // SearchConfig documents `<= 0` as "restore the old fixed cadence", which is
    // the control arm for the #102 early exit -- so this flag must NOT get the
    // positivity guard every other integer flag has. Zero is its spelling.
    std::string error;
    const ParseOutcome parsed = parse({"--unproductive-iters", "0"});
    REQUIRE(cbls::bench::validate_search_flags(parsed.flags, kScalar, false, error));
    SearchConfig cfg;
    cbls::bench::apply_search_flags(parsed.flags, cfg);
    REQUIRE(cfg.unproductive_iterations == 0);
}

TEST_CASE("a negative --unproductive-iters is the same run as zero, so it is refused",
          "[bench][flags]") {
    // The engine arms the early exit only on `> 0`, so -1 and 0 produce the
    // IDENTICAL run -- but they record two different `search_config` cells.
    // That breaks the invariant search_config_string() states outright, and
    // that invariant is the justification for refusing the no-effect flag
    // combinations elsewhere in this file.
    std::string error;
    for (const char* value : {"-1", "-300"}) {
        const ParseOutcome parsed = parse({"--unproductive-iters", value});
        REQUIRE_FALSE(cbls::bench::validate_search_flags(parsed.flags, kScalar, false, error));
        REQUIRE(error.find("--unproductive-iters") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------
// Probes: each flag changes the run, not merely the config object
// ---------------------------------------------------------------------------

TEST_CASE("the --no-lns flag stops the repairs the default arm makes", "[bench][flags][probe]") {
    // batch_iterations = 1 puts a batch boundary after every GLS iteration and
    // --perturbation-period 1 makes every one of them a kick, so the default
    // interval of 3 turns roughly a third of them into repairs. The two arms
    // differ in exactly one flag -- `--lns-interval` cannot appear here, since
    // it has no effect alongside `--no-lns` and is refused with it. Nothing
    // depends on machine speed: the budget is 25 GLS iterations, clock off.
    const std::vector<std::string> base = {"--perturbation-period", "1", "--max-iterations", "25"};
    std::vector<std::string> without = base;
    without.emplace_back("--no-lns");

    const SearchResult with_lns = probe(base, build_stagnant_model, /*batch_iterations=*/1);
    const SearchResult no_lns = probe(without, build_stagnant_model, /*batch_iterations=*/1);

    REQUIRE(with_lns.termination == TerminationReason::IterationLimit);
    REQUIRE(with_lns.lns_repairs > 0);  // not vacuous: the default arm really repairs
    REQUIRE(no_lns.lns_repairs == 0);
    // The kicks themselves survive -- --no-lns removes the expensive half of
    // diversification, not diversification.
    REQUIRE(no_lns.perturbations > 0);
}

TEST_CASE("the --lns-interval flag changes how often a kick is a repair", "[bench][flags][probe]") {
    // FJ batches only: a Novelty batch's iteration charge depends on the moves
    // it found, so with compound moves on the two arms' budgets end after
    // different numbers of batches and the kick counts stop being comparable.
    const SearchResult every = probe({"--perturbation-period", "1", "--lns-interval", "1",
                                      "--max-iterations", "25", "--no-compound-moves"},
                                     build_stagnant_model, /*batch_iterations=*/1);
    const SearchResult fifth = probe({"--perturbation-period", "1", "--lns-interval", "5",
                                      "--max-iterations", "25", "--no-compound-moves"},
                                     build_stagnant_model, /*batch_iterations=*/1);
    REQUIRE(fifth.lns_repairs > 0);
    REQUIRE(every.lns_repairs > fifth.lns_repairs);
    // Same number of kicks either way; only their composition changed.
    REQUIRE(every.perturbations == fifth.perturbations);
}

TEST_CASE("the --perturbation-period flag changes the diversification cadence",
          "[bench][flags][probe]") {
    // --no-lns on both arms: the cadence is what is under test, and letting the
    // kicks draw the expensive half of diversification would make the probe
    // slower without making it sharper.
    const SearchResult often =
        probe({"--no-lns", "--perturbation-period", "1", "--max-iterations", "200"},
              build_stagnant_model, /*batch_iterations=*/1);
    const SearchResult rarely =
        probe({"--no-lns", "--perturbation-period", "50", "--max-iterations", "200"},
              build_stagnant_model, /*batch_iterations=*/1);
    REQUIRE(rarely.perturbations > 0);
    REQUIRE(often.perturbations > rarely.perturbations);
}

TEST_CASE("the --unproductive-iters flag changes when a batch gives up", "[bench][flags][probe]") {
    // The #102 route, isolated from the perturbation_period route: 12 batches of
    // 50 iterations never reach a period of 100, so with the exit switched off
    // (`0`, the documented old-cadence arm) the run cannot kick at all. Switched
    // on at 5, a batch that has stopped reducing the real rows ends early and
    // the kick is taken as due.
    const SearchResult early = probe({"--no-lns", "--unproductive-iters", "5",
                                      "--perturbation-period", "100", "--max-iterations", "600"},
                                     build_stagnant_model, /*batch_iterations=*/50);
    const SearchResult never = probe({"--no-lns", "--unproductive-iters", "0",
                                      "--perturbation-period", "100", "--max-iterations", "600"},
                                     build_stagnant_model, /*batch_iterations=*/50);
    REQUIRE(early.perturbations > 0);
    REQUIRE(never.perturbations == 0);
}

/// x >= 5 and x <= 4 cannot both hold, so the run never becomes feasible and the
/// objective row stays inert; z sits only in the objective (minimise -z), so
/// only the objective tie-break and its scan ever move it.
void build_infeasible_with_objective_only_model(Model& m) {
    auto x = m.int_var(0, 10);
    auto z = m.int_var(0, 10);
    m.add_constraint(m.geq(x, m.constant(5.0)));
    m.add_constraint(m.leq(x, m.constant(4.0)));
    m.minimize(m.neg(z));
    m.close();
}

TEST_CASE("the --no-objective-tie-break flag turns the tie-break off", "[bench][flags][probe]") {
    std::array<double, 2> z_final{};
    for (const bool off : {false, true}) {
        std::vector<std::string> args = {"--no-lns", "--no-compound-moves", "--max-iterations",
                                         "2000"};
        if (off) {
            args.emplace_back("--no-objective-tie-break");
        }
        const ParseOutcome parsed = parse(args);
        REQUIRE(parsed.unmatched.empty());
        Model m;
        build_infeasible_with_objective_only_model(m);
        const SearchResult r = run_arm(m, parsed.flags, /*batch_iterations=*/100);
        REQUIRE_FALSE(r.feasible);
        z_final[static_cast<size_t>(off)] = m.var(1).value;
    }
    REQUIRE(z_final[0] == 10.0);  // the default, on, drives z to its best bound
    REQUIRE(z_final[1] == 0.0);   // off: nothing reads z, so it keeps its start
}

TEST_CASE("the --max-iterations flag bounds the run", "[bench][flags][probe]") {
    const SearchResult small =
        probe({"--no-lns", "--max-iterations", "100"}, build_stagnant_model, 1);
    const SearchResult large =
        probe({"--no-lns", "--max-iterations", "500"}, build_stagnant_model, 1);
    REQUIRE(small.termination == TerminationReason::IterationLimit);
    REQUIRE(large.termination == TerminationReason::IterationLimit);
    REQUIRE(small.iterations < large.iterations);
    REQUIRE(small.iterations >= 100);
    REQUIRE(large.iterations >= 500);
}

TEST_CASE("the --no-time-limit flag hands solve() an iteration budget alone",
          "[bench][flags][probe]") {
    // The flag's whole job: solve() disables its wall clock at `time_limit <= 0`,
    // which both runners' `--time-limit > 0` guards otherwise make unreachable.
    const SearchFlags f = parse({"--no-time-limit", "--max-iterations", "200"}).flags;
    REQUIRE(cbls::bench::time_limit_argument(f, 600.0) == 0.0);

    Model m;
    build_stagnant_model(m);
    const SearchResult result = run_arm(m, f, /*batch_iterations=*/1);
    REQUIRE(result.termination == TerminationReason::IterationLimit);

    // And why validate_search_flags insists on the iteration budget: with
    // neither budget the same call does no work at all.
    SearchFlags no_budget = f;
    no_budget.max_iterations = 0;
    Model m2;
    build_stagnant_model(m2);
    const SearchResult empty = run_arm(m2, no_budget, /*batch_iterations=*/1);
    REQUIRE(empty.termination == TerminationReason::NoBudget);
    REQUIRE(empty.iterations == 0);
}

TEST_CASE("the --compound-moves flag changes the batches the search runs",
          "[bench][flags][probe]") {
    // With Novelty Jump on and its probability at 1 every batch is a compound
    // batch, which is a different search from the Feasibility-Jump-only arm.
    // Read off the batch counters, not the iteration count: since #201 that
    // reports the larger of GLS iterations and batches, so an all-Novelty run
    // reports its 300 batches against the FJ arm's 300 GLS iterations.
    const std::vector<std::string> budget = {"--no-lns", "--max-iterations", "300",
                                             "--perturbation-period", "5"};
    std::vector<std::string> on = budget;
    on.insert(on.end(), {"--compound-moves", "--novelty-prob", "1.0"});
    std::vector<std::string> off = budget;
    off.emplace_back("--no-compound-moves");

    const SearchResult off_arm = probe(off, build_stagnant_model, /*batch_iterations=*/10);
    const SearchResult on_arm = probe(on, build_stagnant_model, /*batch_iterations=*/10);
    REQUIRE(off_arm.counters.novelty_batches == 0);
    REQUIRE(on_arm.counters.novelty_batches > 0);
    REQUIRE(on_arm.counters.fj_batches == 0);
}

TEST_CASE("the --novelty-prob flag changes how many batches are compound",
          "[bench][flags][probe]") {
    // Isolates the probability from the switch: both arms have compound moves
    // enabled, so any difference is the probability's doing.
    const std::vector<std::string> budget = {
        "--no-lns", "--compound-moves", "--max-iterations", "300", "--perturbation-period",
        "5",        "--novelty-prob"};
    std::vector<std::string> always = budget;
    always.emplace_back("1.0");
    std::vector<std::string> never = budget;
    never.emplace_back("0.0");

    const SearchResult always_arm = probe(always, build_stagnant_model, /*batch_iterations=*/10);
    const SearchResult never_arm = probe(never, build_stagnant_model, /*batch_iterations=*/10);
    REQUIRE(never_arm.counters.novelty_batches == 0);
    REQUIRE(always_arm.counters.novelty_batches > 0);
    REQUIRE(always_arm.counters.fj_batches == 0);
}

TEST_CASE("the --fpr-prob flag runs fix-propagate-repair batches", "[bench][flags][probe]") {
    // Off (the default) runs none; at 1 every batch is one (#430).
    const std::vector<std::string> budget = {
        "--no-lns", "--max-iterations", "300", "--perturbation-period", "5", "--fpr-prob"};
    std::vector<std::string> always = budget;
    always.emplace_back("1.0");
    std::vector<std::string> never = budget;
    never.emplace_back("0.0");

    const SearchResult always_arm = probe(always, build_stagnant_model, /*batch_iterations=*/10);
    const SearchResult never_arm = probe(never, build_stagnant_model, /*batch_iterations=*/10);
    REQUIRE(never_arm.counters.fpr_batches == 0);
    REQUIRE(always_arm.counters.fpr_batches > 0);
    REQUIRE(always_arm.counters.fpr_batches == always_arm.counters.batches);
}

TEST_CASE("the --fpr-dag-prop flag propagates the nonlinear rows", "[bench][flags][probe]") {
    // Only the DAG rows refute the root, and a refuted root builds no FPR batch
    // (#429), so every batch of the off arm is FPR and none of the on arm's.
    const std::vector<std::string> base = {"--no-lns", "--max-iterations", "50", "--fpr-prob",
                                           "1.0"};
    std::vector<std::string> with_dag = base;
    with_dag.emplace_back("--fpr-dag-prop");

    const SearchResult off = probe(base, build_exp_refuted_model, /*batch_iterations=*/10);
    const SearchResult on = probe(with_dag, build_exp_refuted_model, /*batch_iterations=*/10);
    REQUIRE(off.counters.fpr_batches > 0);
    REQUIRE(on.counters.fpr_batches == 0);
    REQUIRE(on.counters.batches > 0);
}

TEST_CASE("the --lns-repair-fpr flag runs the dive in the LNS repair", "[bench][flags][probe]") {
    // Every kick is a repair; only the arm with the flag dives in one (#432).
    const auto fpr_rounds = [](const std::vector<std::string>& args) {
        const ParseOutcome parsed = parse(args);
        REQUIRE(parsed.unmatched.empty());
        Model m;
        build_stagnant_model(m);
        LNS lns(0.3);
        const SearchResult r = run_arm(m, parsed.flags, /*batch_iterations=*/1, lns);
        REQUIRE(r.lns_repairs > 0);
        const LNS::FprRepairStats& s = lns.fpr_repair_stats();
        return s.dives + s.kept_conflicts + s.root_refuted;
    };
    const std::vector<std::string> base = {"--perturbation-period", "1", "--lns-interval", "1",
                                           "--max-iterations",      "25"};
    std::vector<std::string> with_dive = base;
    with_dive.emplace_back("--lns-repair-fpr");

    REQUIRE(fpr_rounds(base) == 0);
    REQUIRE(fpr_rounds(with_dive) > 0);
}

TEST_CASE("the --diversify-workers flag varies the portfolio's workers", "[bench][flags][probe]") {
    // Novelty off as typed: only the variants of workers 1 and 2 (0.2, 0.8)
    // can run a compound batch. No clock and no feasible point, so every worker
    // runs its iteration budget once on its own seed.
    const auto novelty_batches = [](const std::vector<std::string>& args) {
        const ParseOutcome parsed = parse(args);
        REQUIRE(parsed.unmatched.empty());
        std::string error;
        REQUIRE(cbls::bench::validate_search_flags(parsed.flags, kScalar, false, error));
        REQUIRE(cbls::bench::validate_portfolio_search_flags(parsed.flags, 3, error));
        SearchConfig cfg;
        cfg.batch_iterations = 10;
        cbls::bench::apply_search_flags(parsed.flags, cfg);
        cbls::ParallelConfig par;
        par.n_threads = 3;
        cbls::ParallelSearch ps(3);
        const SearchResult r = ps.solve(
            [] {
                Model m;
                build_stagnant_model(m);
                return m;
            },
            cbls::bench::time_limit_argument(parsed.flags, 0.0), /*seed=*/42, cfg, nullptr, nullptr,
            nullptr, par);
        REQUIRE(r.counters.batches > 0);
        return r.counters.novelty_batches;
    };
    const std::vector<std::string> base = {"--no-lns",
                                           "--compound-moves",
                                           "--novelty-prob",
                                           "0",
                                           "--max-iterations",
                                           "300",
                                           "--perturbation-period",
                                           "5"};
    std::vector<std::string> diversified = base;
    diversified.emplace_back("--diversify-workers");
    REQUIRE(novelty_batches(base) == 0);
    REQUIRE(novelty_batches(diversified) > 0);
}

TEST_CASE("the --no-float-hook flag changes where a continuous run lands",
          "[bench][flags][probe]") {
    // The hook is the only thing that descends the objective over Float
    // variables once a feasible point exists, so removing it must show up in the
    // objective -- on a model whose optimum (0.5, 0.5) is strictly inside the
    // region FeasibilityJump's own start lands in.
    const SearchResult with_hook =
        probe({"--max-iterations", "2000"}, build_continuous_model, /*batch_iterations=*/50);
    const SearchResult without_hook = probe({"--max-iterations", "2000", "--no-float-hook"},
                                            build_continuous_model, /*batch_iterations=*/50);
    REQUIRE(with_hook.feasible);
    REQUIRE(without_hook.feasible);
    REQUIRE(with_hook.objective != without_hook.objective);
    // Not merely different: the hook is what gets this model near its optimum.
    REQUIRE(with_hook.objective < without_hook.objective);
}

namespace {

/// min x^2 + y^2 + z^2 s.t. x + y + z == 3: the optimum (1, 1, 1) is reached
/// only by moving along the equality, which a step on one coordinate at a
/// time cannot do without leaving it.
void build_plane_model(Model& m) {
    const int32_t x = m.float_var(-5, 5);
    const int32_t y = m.float_var(-5, 5);
    const int32_t z = m.float_var(-5, 5);
    const int32_t two = m.constant(2.0);
    m.add_constraint(m.eq_expr(m.sum({x, y, z}), m.constant(3.0)));
    m.minimize(m.sum({m.pow_expr(x, two), m.pow_expr(y, two), m.pow_expr(z, two)}));
    m.close();
}

/// x^2 + y^2 == 4 and x * y == 1: no single-variable jump satisfies both, so
/// the first one-move batch ends infeasible.
void build_coupled_model(Model& m) {
    const int32_t x = m.float_var(-3, 3);
    const int32_t y = m.float_var(-3, 3);
    const int32_t two = m.constant(2.0);
    m.add_constraint(m.eq_expr(m.sum({m.pow_expr(x, two), m.pow_expr(y, two)}), m.constant(4.0)));
    m.add_constraint(m.eq_expr(m.prod(x, y), m.constant(1.0)));
    m.minimize(m.sum({x, y}));
    m.close();
}

}  // namespace

TEST_CASE("the --nlp-polish flag moves along an equality the float hook cannot",
          "[bench][flags][probe]") {
    // Two batches: the projected step reaches the optimum in one hook call,
    // which FJ and the coordinate hook do only over many.
    const SearchResult plain =
        probe({"--max-iterations", "20"}, build_plane_model, /*batch_iterations=*/10);
    const SearchResult polished = probe({"--max-iterations", "20", "--nlp-polish"},
                                        build_plane_model, /*batch_iterations=*/10);
    REQUIRE(plain.feasible);
    REQUIRE(polished.feasible);
    CAPTURE(plain.objective, polished.objective);
    REQUIRE(polished.objective < plain.objective - 1e-3);
    REQUIRE(polished.objective < 3.01);
}

TEST_CASE("the --nlp-restore flag hands the NLP hook infeasible batches", "[bench][flags][probe]") {
    const SearchResult polish_only = probe({"--max-iterations", "200", "--nlp-polish"},
                                           build_coupled_model, /*batch_iterations=*/1);
    const SearchResult restoring =
        probe({"--max-iterations", "200", "--nlp-polish", "--nlp-restore"}, build_coupled_model,
              /*batch_iterations=*/1);
    REQUIRE(polish_only.counters.inner_solver_infeasible_calls == 0);
    REQUIRE(restoring.counters.inner_solver_infeasible_calls > 0);
}

namespace {

/// x, y in [-5, 5] under x + y <= 20, which never binds: FJ's closest-to-zero
/// start (0, 0) is feasible, so a pure-feasibility run returns its start.
void build_slack_model(Model& m) {
    const int32_t x = m.float_var(-5, 5);
    const int32_t y = m.float_var(-5, 5);
    m.add_constraint(m.leq(m.sum({x, y}), m.constant(20.0)));
    m.close();
}

}  // namespace

TEST_CASE("the --float-jitter flag moves the Float start", "[bench][flags][probe]") {
    const SearchResult natural =
        probe({"--max-iterations", "10"}, build_slack_model, /*batch_iterations=*/10);
    const SearchResult jittered = probe({"--max-iterations", "10", "--float-jitter", "0.5"},
                                        build_slack_model, /*batch_iterations=*/10);
    REQUIRE(natural.feasible);
    REQUIRE(jittered.feasible);
    REQUIRE(natural.best_state.values == std::vector<double>{0.0, 0.0});
    // The scale at x = 0 is max(1, |x|) = 1, so each moves by at most 0.5.
    for (const double v : jittered.best_state.values) {
        CAPTURE(v);
        REQUIRE(v != 0.0);
        REQUIRE(std::abs(v) <= 0.5);
    }
    // skip_init keeps the caller's assignment whole, jitter included: a
    // portfolio's restarts rely on it.
    Model kept;
    build_slack_model(kept);
    kept.var_mut(0).value = 1.0;
    kept.var_mut(1).value = 2.0;
    SearchConfig cfg;
    cfg.skip_init = true;
    cfg.float_start_jitter = 0.5;
    cfg.max_iterations = 10;
    cfg.batch_iterations = 10;
    const SearchResult r = cbls::solve(kept, /*time_limit=*/0.0, /*seed=*/42, nullptr, nullptr,
                                       /*lns_interval=*/3, nullptr, cfg);
    REQUIRE(r.feasible);
    REQUIRE(r.best_state.values == std::vector<double>{1.0, 2.0});
}

// ---------------------------------------------------------------------------
// The structural flags and the per-runner mask (#198)
// ---------------------------------------------------------------------------

TEST_CASE("every structural flag sets the field it claims", "[bench][flags]") {
    const ParseOutcome parsed =
        parse({"--structural-prob", "0.75", "--structural-selection", "best_of_sample",
               "--structural-sample-size", "3", "--neighbours", "4"});
    REQUIRE(parsed.unmatched.empty());
    std::string error;
    REQUIRE(cbls::bench::validate_search_flags(parsed.flags, kStructural, false, error));
    SearchConfig cfg;
    cbls::bench::apply_search_flags(parsed.flags, cfg);
    REQUIRE(cfg.structural_batch_probability == 0.75);
    REQUIRE(cfg.structural_selection == cbls::StructuralSelection::BestOfSample);
    REQUIRE(cfg.structural_sample_size == 3);
    const RoutingFixture fx;
    const auto list = cbls::bench::neighbours_argument(
        parsed.flags, RoutingFixture::kCustomers, [&fx](int a, int b) { return fx.cost(a, b); });
    REQUIRE(list != nullptr);
    REQUIRE(list->of(0).size() == 4);
    // Unflagged, the engine's defaults are untouched: automatic probability and
    // no neighbour list.
    const SearchFlags defaults;
    SearchConfig untouched;
    cbls::bench::apply_search_flags(defaults, untouched);
    REQUIRE(untouched.structural_batch_probability == SearchConfig{}.structural_batch_probability);
    REQUIRE(cbls::bench::neighbours_argument(defaults, 10, [](int, int) { return 0.0; }) ==
            nullptr);
}

TEST_CASE("a List runner's cell records the structural arm and omits the scalar flags",
          "[bench][flags]") {
    REQUIRE(cbls::bench::search_config_string(SearchFlags{}, kStructural) ==
            "lns=on;lns_interval=3;perturbation_period=100;max_iterations=0;time_limit=on;"
            "structural_prob=auto;structural_selection=first_improving;"
            "structural_sample_size=8;neighbours=off");
    // `auto` is recorded as the policy it runs (#203): with a list that is
    // granular_best, and spelling it out is the same arm under the same cell.
    const SearchFlags with_list = parse({"--neighbours", "20"}).flags;
    const SearchFlags spelled =
        parse({"--structural-selection", "granular_best", "--neighbours", "20"}).flags;
    REQUIRE(cbls::bench::search_config_string(with_list, kStructural) ==
            "lns=on;lns_interval=3;perturbation_period=100;max_iterations=0;time_limit=on;"
            "structural_prob=auto;structural_selection=granular_best;"
            "structural_sample_size=8;neighbours=20");
    REQUIRE(cbls::bench::search_config_string(spelled, kStructural) ==
            cbls::bench::search_config_string(with_list, kStructural));
    REQUIRE(cbls::bench::search_config_string(
                parse({"--structural-selection", "first_improving"}).flags, kStructural) ==
            cbls::bench::search_config_string(SearchFlags{}, kStructural));
    const SearchFlags f = parse({"--structural-prob", "1", "--structural-selection",
                                 "violation_guided", "--neighbours", "20"})
                              .flags;
    REQUIRE(cbls::bench::search_config_string(f, kStructural) ==
            "lns=on;lns_interval=3;perturbation_period=100;max_iterations=0;time_limit=on;"
            "structural_prob=1;structural_selection=violation_guided;"
            "structural_sample_size=8;neighbours=20");
}

TEST_CASE("a flag outside the runner's families is refused, not recorded", "[bench][flags]") {
    std::string error;
    // Structural flags on a scalar runner -- even restated at the default,
    // which is still a flag that would be accepted and read by nothing.
    for (const std::vector<std::string>& args :
         std::vector<std::vector<std::string>>{{"--structural-prob", "1"},
                                               {"--structural-selection", "first_improving"},
                                               {"--structural-sample-size", "8"},
                                               {"--neighbours", "5"}}) {
        REQUIRE_FALSE(cbls::bench::validate_search_flags(parse(args).flags, kScalar, false, error));
        REQUIRE(error.find(args.front()) != std::string::npos);
    }
    // Scalar-only flags on a List runner.
    for (const std::vector<std::string>& args :
         std::vector<std::vector<std::string>>{{"--no-float-hook"},
                                               {"--compound-moves"},
                                               {"--no-compound-moves"},
                                               {"--novelty-prob", "0.5"},
                                               {"--unproductive-iters", "300"}}) {
        REQUIRE_FALSE(
            cbls::bench::validate_search_flags(parse(args).flags, kStructural, false, error));
        REQUIRE(error.find(args.front()) != std::string::npos);
    }
    // A List runner that supplies no cost does not declare the neighbour
    // family, and the flag is refused rather than ignored.
    const unsigned no_cost = kStructural & ~cbls::bench::kNeighbourSearchFlags;
    REQUIRE_FALSE(cbls::bench::validate_search_flags(parse({"--neighbours", "5"}).flags, no_cost,
                                                     false, error));
    REQUIRE(error.find("--neighbours") != std::string::npos);
    // The common flags are taken everywhere.
    for (const unsigned families : {kScalar, kStructural, no_cost}) {
        REQUIRE(cbls::bench::validate_search_flags(
            parse({"--no-lns", "--perturbation-period", "7", "--max-iterations", "9"}).flags,
            families, false, error));
    }
}

TEST_CASE("structural flag values the engine cannot use are refused", "[bench][flags]") {
    std::string error;
    auto rejected = [&error](const std::vector<std::string>& args) {
        return !cbls::bench::validate_search_flags(parse(args).flags, kStructural, false, error);
    };
    REQUIRE(rejected({"--structural-prob", "1.5"}));
    REQUIRE(error.find("--structural-prob") != std::string::npos);
    // "Automatic" is the default and is spelled by omitting the flag.
    REQUIRE(rejected({"--structural-prob", "-1"}));
    REQUIRE(rejected({"--structural-prob", "nope"}));
    REQUIRE(
        rejected({"--structural-selection", "best_of_sample", "--structural-sample-size", "0"}));
    REQUIRE(rejected(
        {"--structural-selection", "best_of_sample", "--structural-sample-size", "3000000000"}));
    REQUIRE(rejected({"--neighbours", "0"}));
    REQUIRE(error.find("--neighbours") != std::string::npos);
    REQUIRE(rejected({"--neighbours", "-2"}));
    // The no-effect pairs: the sample size is inert under first_improving, and
    // at probability 0 no structural batch runs to read any of them.
    REQUIRE(rejected({"--structural-sample-size", "4"}));
    REQUIRE(error.find("--structural-sample-size") != std::string::npos);
    // ...including under `auto` without a list, which runs first_improving;
    // with a list `auto` is granular_best (#203), which reads it.
    REQUIRE(rejected({"--structural-selection", "auto", "--structural-sample-size", "4"}));
    REQUIRE_FALSE(rejected({"--neighbours", "5", "--structural-sample-size", "4"}));
    REQUIRE(rejected({"--structural-prob", "0", "--neighbours", "5"}));
    REQUIRE(rejected({"--structural-prob", "0", "--structural-selection", "violation_guided"}));
    REQUIRE_FALSE(rejected({"--structural-prob", "0"}));
    // granular_best without a neighbour list is violation_guided by another name.
    REQUIRE(rejected({"--structural-selection", "granular_best"}));
    REQUIRE(error.find("granular_best") != std::string::npos);
    REQUIRE_FALSE(rejected({"--structural-selection", "granular_best", "--neighbours", "5"}));
    // -0 is the 0 arm, and must be recorded as it: one run, one cell.
    REQUIRE(
        cbls::bench::search_config_string(parse({"--structural-prob", "-0"}).flags, kStructural) ==
        cbls::bench::search_config_string(parse({"--structural-prob", "0"}).flags, kStructural));
    REQUIRE(cbls::bench::search_config_string(parse({"--novelty-prob", "-0"}).flags, kScalar) ==
            cbls::bench::search_config_string(parse({"--novelty-prob", "0"}).flags, kScalar));
    // K past the instance's other elements is clamped by nearest_neighbours,
    // so the runner refuses it against its universe.
    REQUIRE(cbls::bench::validate_neighbours(parse({"--neighbours", "9"}).flags, 10, error));
    REQUIRE_FALSE(cbls::bench::validate_neighbours(parse({"--neighbours", "10"}).flags, 10, error));
    REQUIRE(error.find("--neighbours") != std::string::npos);
    REQUIRE(cbls::bench::validate_neighbours(SearchFlags{}, 1, error));
    // Restating the default at probability 0 is still the 0 arm, under either
    // spelling: without a list `auto` runs first_improving (#203).
    REQUIRE_FALSE(rejected({"--structural-prob", "0", "--structural-selection", "first_improving",
                            "--structural-sample-size", "8"}));
    REQUIRE_FALSE(rejected({"--structural-prob", "0", "--structural-selection", "auto"}));
}

TEST_CASE("the --structural-prob flag changes the batch mix", "[bench][flags][probe]") {
    // On a List-only model the automatic setting is 1.0 (#201); an explicit 0.5
    // is honoured, so half the batches become (empty) FJ batches.
    const std::vector<std::string> budget = {"--no-lns", "--max-iterations", "200",
                                             "--no-time-limit"};
    std::vector<std::string> half = budget;
    half.insert(half.end(), {"--structural-prob", "0.5"});
    const SearchResult auto_arm = structural_probe(budget);
    const SearchResult half_arm = structural_probe(half);
    REQUIRE(auto_arm.counters.fj_batches == 0);
    REQUIRE(half_arm.counters.fj_batches > 0);
    REQUIRE(half_arm.counters.structural_batches > 0);
}

TEST_CASE("the --structural-selection flag changes how many candidates are scored",
          "[bench][flags][probe]") {
    const std::vector<std::string> budget = {"--no-lns", "--max-iterations", "50",
                                             "--no-time-limit", "--structural-selection"};
    std::vector<std::string> first = budget;
    first.emplace_back("first_improving");
    std::vector<std::string> best = budget;
    best.emplace_back("best_of_sample");
    const SearchResult first_arm = structural_probe(first);
    const SearchResult best_arm = structural_probe(best);
    REQUIRE(first_arm.counters.structural_moves_tried != best_arm.counters.structural_moves_tried);
}

TEST_CASE("the --structural-sample-size flag changes how many candidates are scored",
          "[bench][flags][probe]") {
    const std::vector<std::string> budget = {"--no-lns",
                                             "--max-iterations",
                                             "50",
                                             "--no-time-limit",
                                             "--structural-selection",
                                             "best_of_sample",
                                             "--structural-sample-size"};
    std::vector<std::string> small = budget;
    small.emplace_back("1");
    std::vector<std::string> large = budget;
    large.emplace_back("40");
    const SearchResult small_arm = structural_probe(small);
    const SearchResult large_arm = structural_probe(large);
    REQUIRE(large_arm.counters.structural_moves_tried > small_arm.counters.structural_moves_tried);
}

TEST_CASE("the --neighbours flag changes the structural trajectory", "[bench][flags][probe]") {
    // A neighbour list redirects the built-in generators' targets, so the same
    // seed walks a different path. Read off the full set of observables a run
    // reports; any one of them differing is a different run.
    const std::vector<std::string> budget = {"--no-lns", "--max-iterations", "100",
                                             "--no-time-limit"};
    std::vector<std::string> near = budget;
    near.insert(near.end(), {"--neighbours", "2"});
    const SearchResult uniform = structural_probe(budget);
    const SearchResult granular = structural_probe(near);
    const bool differs =
        uniform.objective != granular.objective ||
        uniform.counters.structural_moves_tried != granular.counters.structural_moves_tried ||
        uniform.counters.structural_moves_accepted != granular.counters.structural_moves_accepted;
    REQUIRE(differs);
}
