add_executable(cbls_tests
    test_dag.cpp
    test_structured_trajectory.cpp
    test_list_partition.cpp
    test_lns_ruin_recreate.cpp
    test_granular_moves.cpp
    test_pair_lambda.cpp
    test_expr.cpp
    test_moves.cpp
    test_search.cpp
    test_structural_equivalence.cpp
    test_structural_batch.cpp
    test_no_jumpable.cpp
    test_parallel.cpp
    test_initialization.cpp
    test_violation_delta.cpp
    test_nonfinite_guard.cpp
    test_feasibility_jump.cpp
    test_fj_violated_set.cpp
    test_fj_lazy_decay.cpp
    test_fj_trajectory_fence.cpp
    test_fj_scan_set.cpp
    test_fj_objective_row.cpp
    test_fj_objective_tie.cpp
    test_fj_novelty_incremental.cpp
    test_linear_jump.cpp
    test_perturb.cpp
    test_unbounded_domain.cpp
    test_uc_chped.cpp
    test_uc_chped_trace.cpp
    test_uc_dispatch.cpp
    test_uc_search.cpp
    test_uc_hook.cpp
    test_inner_solver.cpp
    test_nlp_polish.cpp
    test_callback.cpp
    test_io.cpp
    test_io_mps.cpp
    test_bound_propagation.cpp
    test_domain_propagation.cpp
    test_dag_propagation.cpp
    test_fpr.cpp
    test_lns_fpr.cpp
    test_mipfeas.cpp
    test_bench_flags.cpp
    test_minlplib.cpp
    test_setcover.cpp
    test_cvrp.cpp
    test_model_share.cpp
    test_cone_cache.cpp
    test_build_after_close.cpp
    test_throughput.cpp
    test_stop.cpp
    test_counters.cpp
    test_tracer.cpp
    test_executor.cpp
    test_element_rounding.cpp
    test_domain_errors.cpp
    test_domain_rows.cpp
    test_correctness_audit.cpp
)
target_link_libraries(cbls_tests PRIVATE cbls_lib Catch2::Catch2WithMain)
target_include_directories(cbls_tests PRIVATE ${CMAKE_SOURCE_DIR} ${json_SOURCE_DIR}/include)

include(Catch)
# Everything except the [timing] class, which is registered separately below so
# each of its members can carry ctest properties (catch_discover_tests registers
# at build time, so set_tests_properties cannot reach the tests it creates).
#
# [slow] is discovered by a second call rather than excluded, because that is
# the only way to attach a LABELS property to a subset: PROPERTIES applies to
# the whole call, and Catch2 3.5.2 has no tag-to-label mapping. Two calls do not
# collide -- Catch.cmake derives its generated filenames from a hash of the
# arguments. Discovering them (rather than lumping them into one add_test) keeps
# per-test granularity and lets ctest -j run them in parallel; collapsing the
# slow solves into one serial invocation would make the full suite far slower
# than it is.
#
# The 4 [slow]-tagged tests are the UC-CHPED benchmark solves. The remaining 902 (891 discovered, plus the
# eleven tests registered outside discovery that carry no slow label -- the five
# hand-registered here, timing_structural_batch_deadline, hang_guard_iteration_only_portfolio,
# hang_guard_novelty_zero_move_batch, hang_guard_nonpositive_batch_iterations
# and hang_guard_nl_placement_counts, and the two shell gate tests clang_tidy_gate_probe and
# gate_lib_shell_test, the docs_build test (#466) and the example_minlplib, example_mip
# (#470) and example_cvrp (#469) tests in the root CMakeLists.txt)
# finish in ~12s with `-j`, the `ctest -LE slow` loop to run before committing (no hook runs it).
# pre-push still runs everything.
#
# Measured 2026-09-26 at 566 tests: these four took 2.9-6.6s each, under the
# ~10s tagging threshold on either basis. Re-derive before assuming they still earn
# the tag -- "measure both ways before tagging" applies to KEEPING a tag as
# much as to adding one.
#
# The roster is therefore 914 ctest tests: 895 discovered here, the 10
# hand-registered ones below, the 2 non-Catch2 shell gate tests, 2
# consumer tests (#447), docs_build (#466) and the 3 example tests (#470, #469) the root
# CMakeLists.txt registers, and the wheel_smoke
# test (#463) python/CMakeLists.txt registers. The 905 Catch2 ones are four more than the 901
# TEST_CASEs in tests/*.cpp, because the four hang_guard_* tests are both
# discovered and hand-registered -- see their notes below. `ctest -N -L slow` reports 12, not 4 --
# wheel_smoke, the two consumer tests, the three #125 throughput floors and #191's and #461's
# deadlines carry the slow LABEL without the Catch2 [slow] TAG. Re-derive with `ctest -N`, never by incrementing.
#
# SKIP_RETURN_CODE 4 maps Catch2's SKIP() onto ctest's "Skipped" rather than a
# failure. Its users: the throughput floors, which skip outside an optimised
# build (tests/test_throughput.cpp), and the tests pinned to libstdc++'s
# <random> distributions, which skip off libstdc++ (tests/libstdcxx_rng.h,
# #355; on Linux they run).
catch_discover_tests(cbls_tests
    TEST_SPEC "~[timing]~[slow]"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    PROPERTIES SKIP_RETURN_CODE 4)

catch_discover_tests(cbls_tests
    TEST_SPEC "[slow]~[timing]"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    PROPERTIES SKIP_RETURN_CODE 4 LABELS "slow")

# The [timing] class: tests whose subject is the clock. Each is hand-registered
# by its exact Catch2 test-case name rather than discovered, so it can carry a
# TIMEOUT and be quarantined individually (catch_discover_tests registers at
# build time, so set_tests_properties cannot reach the tests it creates). The
# [timing] tag is also what keeps every one of them out of BOTH
# catch_discover_tests calls above — tag them [slow] instead and they would be
# discovered *and* hand-registered, i.e. run twice.
#
# Issue #104: timing_structural_batch_deadline, (#191)
# timing_inner_solver_hook_deadline and (#461) timing_uc_hook_ils_deadline are
# the suite's only HAND-REGISTERED wall-clock-duration assertions. Discovered tests bound durations too -- two
# stop-flag tests in test_parallel.cpp assert elapsed seconds as a "did the stop
# arrive at all" detector, with generous slack. Don't
# add another without a reason as concrete as #105's or #191's (each pins a
# user-facing budget contract that a run once broke, and each sits beside a
# deterministic discriminator of the mechanism).
add_test(NAME timing_structural_batch_deadline
    COMMAND cbls_tests "structural batch respects the wall-clock deadline"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(timing_structural_batch_deadline
    PROPERTIES LABELS "timing" TIMEOUT 60 SKIP_RETURN_CODE 4)

# #191: a FloatIntensifyHook pass that would run for seconds must end at the
# solve's deadline. LABELS "timing;slow" keeps its wall-clock half-second out of
# the `ctest -LE slow` fast set, as for the #125 floors below; TIMEOUT 60
# so a regression (6.7 s on the pre-#191 engine) fails on the assertion, which
# names the problem, rather than on the timeout.
add_test(NAME timing_inner_solver_hook_deadline
    COMMAND cbls_tests "solve returns within its budget when an intensification pass would outlast it"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(timing_inner_solver_hook_deadline
    PROPERTIES LABELS "timing;slow" TIMEOUT 60 SKIP_RETURN_CODE 4)

# #461: the UC hook's ILS deadline bounds its re-descent too. Sits beside the
# hook's deterministic stop-poll test; LABELS and TIMEOUT as for #191's.
add_test(NAME timing_uc_hook_ils_deadline
    COMMAND cbls_tests "uc hook ILS stops at its deadline mid re-descent"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(timing_uc_hook_ils_deadline
    PROPERTIES LABELS "timing;slow" TIMEOUT 60 SKIP_RETURN_CODE 4)

# A hang regression needs a TIMEOUT to report itself, so this one is
# hand-registered too (catch_discover_tests registers at build time, so
# set_tests_properties cannot reach the tests it creates). It is tagged
# [parallel] rather than [timing] so it stays OUT of the hand-registration
# collision the [timing] note above describes -- and, unlike [timing], it is
# also discovered by the first catch_discover_tests call above, which is
# deliberate: the property being pinned is cheap and belongs in the fast set.
# The duplicate registration costs one extra sub-second run.
add_test(NAME hang_guard_iteration_only_portfolio
    COMMAND cbls_tests "an iteration-only portfolio returns instead of restarting forever"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(hang_guard_iteration_only_portfolio
    PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 4)

# #209 review: a Novelty batch whose search applies no move must still reach the
# deadline. The failure mode is a hang, which only a TIMEOUT reports, so it is
# hand-registered as well as discovered, like the hang guard above.
add_test(NAME hang_guard_novelty_zero_move_batch
    COMMAND cbls_tests "a Novelty batch that applies no move still stops at the deadline"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(hang_guard_novelty_zero_move_batch
    PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 4)

# #211: a non-positive SearchConfig::batch_iterations is refused at the API.
# Unfixed, the batch ran unlimited under an iteration-only budget and hung, so
# this is a hang guard too: hand-registered with a TIMEOUT as well as discovered.
add_test(NAME hang_guard_nonpositive_batch_iterations
    COMMAND cbls_tests "a non-positive batch_iterations is refused rather than run unbounded"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(hang_guard_nonpositive_batch_iterations
    PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 4)

# #290: NL header placement counts beyond the variable count are refused. Unfixed,
# a 4e18 count made the discrete-column marking loop ~4e18 times, so this is a
# hang guard too: hand-registered with a TIMEOUT as well as discovered.
add_test(NAME hang_guard_nl_placement_counts
    COMMAND cbls_tests "NL reader refuses nonlinear or discrete counts outside the variable count"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(hang_guard_nl_placement_counts
    PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 4)

# Issue #125: one throughput floor per benchmarked problem class — a floor on
# GLS iterations completed inside a fixed wall-clock budget, not a ceiling on
# duration. See tests/test_throughput.cpp for the measurement provenance behind
# each floor.
#
# LABELS "timing;slow": `timing` keeps the class greppable, `slow` keeps their
# three wall-clock seconds out of the `ctest -LE slow` fast set (the issue
# asks for that explicitly). They are therefore counted by `ctest -L slow` while
# carrying no Catch2 [slow] tag — the tag and the ctest label are different
# things here, which is why the two roster counts differ.
#
# TIMEOUT 60 against a 1s budget: generous on purpose. A cripple or a regression
# should fail on the iteration floor, which names the problem, rather than on a
# timeout, which does not.
add_test(NAME timing_throughput_milp_feasibility
    COMMAND cbls_tests "MILP feasibility throughput floor"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME timing_throughput_nonconvex_minlp
    COMMAND cbls_tests "non-convex MINLP throughput floor"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME timing_throughput_unit_commitment
    COMMAND cbls_tests "unit-commitment throughput floor"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(
    timing_throughput_milp_feasibility
    timing_throughput_nonconvex_minlp
    timing_throughput_unit_commitment
    PROPERTIES LABELS "timing;slow" TIMEOUT 60 SKIP_RETURN_CODE 4)
