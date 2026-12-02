cmake_minimum_required(VERSION 3.15)

# CMake 4 no longer picks a macOS SDK, so compile_commands.json carries no
# -isysroot and the pinned clang-tidy finds no libc++ headers; name the default
# SDK for xcrun to resolve, unless the caller, a toolchain file or SDKROOT chose
# one (#476). An empty value counts as unset: FORCE replaces the empty entry an
# earlier CMake 4 configure cached, and an explicit -DCMAKE_OSX_SYSROOT= too.
if(CMAKE_HOST_APPLE AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR
   AND NOT CMAKE_OSX_SYSROOT AND NOT DEFINED ENV{SDKROOT}
   AND NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    set(CMAKE_OSX_SYSROOT macosx CACHE STRING "macOS SDK, by name or path" FORCE)
endif()

project(cbls VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Under add_subdirectory or FetchContent, cbls is the parent's library only: no
# tests, examples or benchmarks by default, and the parent's build type and git
# config left alone (#447). PROJECT_IS_TOP_LEVEL needs CMake 3.21.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CBLS_IS_TOP_LEVEL ON)
else()
    set(CBLS_IS_TOP_LEVEL OFF)
endif()

# Most of this project's test suite is real solver runs, so an unoptimized build
# costs the full ctest cycle roughly 8x. Nothing set a build type, which means the
# documented `cmake -B build` produced -O0 binaries and every push paid for it.
# Only default it: an explicit -DCMAKE_BUILD_TYPE still wins, and multi-config
# generators (which ignore the variable and set CMAKE_CONFIGURATION_TYPES instead)
# are left alone.
if(CBLS_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type; defaults to Release because the suite is solver runs" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
                 Debug Release RelWithDebInfo MinSizeRel)
    message(STATUS "CMAKE_BUILD_TYPE not set; defaulting to Release")
endif()

# ccache, when the machine has it. pre-push runs `rm -rf build`, so without a
# compile cache every push recompiles from scratch; with one the object tree is
# restored from cache instead. Optional by design -- it is a system package that
# cannot be committed, so a machine without it just builds normally.
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    message(STATUS "ccache: ${CCACHE_PROGRAM}")
endif()

# Measurement builds: sanitizers and profiling symbols. Both default to off, so
# a *fresh* gated build (`cmake -B build ...` per CLAUDE.md, passing neither
# flag) is untouched by them. Both are cache entries, though, so configuring
# `build/` with one once keeps it there through every later flag-less
# `cmake -B build`. pre-push builds in its own worktree, so it is unaffected,
# but every by-hand `ctest` and clang-tidy run reads `build/`. Each therefore
# wants its OWN build directory -- `build-asan/`, `build-profile/` -- and never
# `build/`. `.gitignore` covers `build*/`. Recipes: dev/profiling.md.
#
# Declared here rather than beside the CBLS_BUILD_* options at the bottom of
# this file because add_compile_options()/add_link_options() reach only targets
# created *after* the call, and that has to include Catch2 and the benchmark
# runners -- a sanitizer applied to some translation units and not others
# links, then reports garbage.
set(CBLS_SANITIZE "" CACHE STRING
    "Sanitizers to build with, e.g. address,undefined,float-cast-overflow (empty: off)")
option(CBLS_PROFILE
       "Add debug symbols and frame pointers on top of the build type" OFF)

if(CBLS_SANITIZE OR CBLS_PROFILE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR
            "CBLS_SANITIZE/CBLS_PROFILE pass GCC/Clang flags, and this is "
            "'${CMAKE_CXX_COMPILER_ID}'. Configure without them.")
    endif()
endif()

if(CBLS_SANITIZE)
    # -g and frame pointers are not cosmetic here: without them a sanitizer
    # report is a list of addresses. The build type stays whatever the caller
    # asked for (Release by default) -- ASan works at -O2 and an -O0 sanitizer
    # run of this suite is unusably slow.
    # A CMake list (`-DCBLS_SANITIZE="address;undefined"`) would expand into two
    # arguments, the second of which GCC reads as an input filename and fails on
    # at link. Normalise to the comma form the compiler wants.
    string(REPLACE ";" "," CBLS_SANITIZE_FLAGS "${CBLS_SANITIZE}")
    # -UNDEBUG keeps assert() live at whatever -O the caller picked. #156 replaced
    # the per-node child vectors -- where an over-long index was a heap overflow
    # ASan reported -- with slices of one block, where the same read lands on the
    # next node's children and ASan sees nothing. The asserts in child_val and
    # ConstSpan are then the only check, and Release (the default here) defines
    # NDEBUG away.
    add_compile_options(-fsanitize=${CBLS_SANITIZE_FLAGS} -fno-omit-frame-pointer -g -UNDEBUG)
    add_link_options(-fsanitize=${CBLS_SANITIZE_FLAGS})
    message(STATUS "sanitizers: -fsanitize=${CBLS_SANITIZE_FLAGS}")
endif()

if(CBLS_PROFILE)
    # For perf/jemalloc-heap symbolisation on an otherwise optimized binary.
    # Release omits frame pointers, which costs a profiler its call graph.
    add_compile_options(-fno-omit-frame-pointer -g)
    # Multi-config generators leave CMAKE_BUILD_TYPE empty; say so rather than
    # trailing off after "on top of ".
    set(CBLS_PROFILE_ON "${CMAKE_BUILD_TYPE}")
    if(NOT CBLS_PROFILE_ON)
        set(CBLS_PROFILE_ON "the selected configuration")
    endif()
    message(STATUS "profiling: frame pointers + debug symbols on top of "
                   "${CBLS_PROFILE_ON}")
endif()

option(CBLS_INSTALL_GIT_HOOKS
       "Point this checkout's core.hooksPath at the tracked .githooks/" ON)

# The git hooks live in .githooks/ under version control, so a fresh clone gets
# them for free -- but git only runs hooks from core.hooksPath, which is
# per-checkout local config and therefore cannot be committed. Configuring the
# project sets it, which is the one step every contributor already performs.
# Only an unset hooksPath, or one already pointing at .githooks, is touched.
# The top-level guard matters: without it, a project that vendors cbls via
# add_subdirectory or FetchContent would get core.hooksPath written into *its*
# repository.
if(CBLS_INSTALL_GIT_HOOKS
   AND CBLS_IS_TOP_LEVEL
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" config --get core.hooksPath
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE CBLS_HOOKS_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(NOT CBLS_HOOKS_PATH)
            execute_process(
                COMMAND "${GIT_EXECUTABLE}" config core.hooksPath .githooks
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                RESULT_VARIABLE CBLS_HOOKS_RC)
            # Reporting success unconditionally would hide a failed write (a
            # read-only .git, a locked config) behind a green configure, and
            # every gate would then be silently absent.
            if(CBLS_HOOKS_RC EQUAL 0)
                message(STATUS "git hooks: core.hooksPath -> .githooks")
            else()
                message(WARNING
                    "git hooks: could not set core.hooksPath (git exited "
                    "${CBLS_HOOKS_RC}). The tracked hooks under .githooks/ are "
                    "NOT running. Fix with: git config core.hooksPath .githooks")
            endif()
        elseif(NOT CBLS_HOOKS_PATH STREQUAL ".githooks")
            message(WARNING
                "git hooks: core.hooksPath is '${CBLS_HOOKS_PATH}', not '.githooks'. "
                "The tracked hooks under .githooks/ are NOT running. "
                "Fix with: git config core.hooksPath .githooks")
        endif()
    endif()
endif()

# Compression libraries (required for MPS .gz reader; bzip2 optional). Each is
# found again by cmake/cblsConfig.cmake.in for an installed copy's consumers.
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
option(CBLS_USE_BZIP2 "Enable bzip2 (.bz2) support in the MPS reader" OFF)
if(CBLS_USE_BZIP2)
    find_package(BZip2 REQUIRED)
endif()

# FetchContent (shared by library, tests, benchmarks, CLI)
include(FetchContent)

# GIT_SHALLOW is safe on both dependencies below because each is pinned to a tag
# rather than a moving branch. json is header-only and its 4500-commit history is
# never read. Measured: a cold configure drops 32s -> 21s and _deps/ 359MB ->
# 214MB. The remainder is json's working tree, which shallow cloning cannot help.
#
# Only json's headers are used (${json_SOURCE_DIR}/include), never its target.
# SOURCE_SUBDIR names a directory with no CMakeLists.txt, so MakeAvailable
# populates the source without adding json's project: a parent with its own
# nlohmann_json target then gets no duplicate (#447).
FetchContent_Declare(json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR headers-only-no-cmake
)
FetchContent_MakeAvailable(json)

# Compiler warnings, for first-party targets only (issue #171).
#
# -Wall -Wextra reach clang-tidy through compile_commands.json, and that is the
# reason they are here: `clang-diagnostic-*` in .clang-tidy can only report a
# diagnostic the compile command turned on (-Wunused-variable, the -Wextra set).
# -Wswitch -- what reports a NodeOp that some `default:`-free switch in
# src/dag.cpp or src/io.cpp does not handle -- is on by default in clang but
# only under -Wall in GCC, the compiler the Linux build uses, whose output is
# also checked by hand before a push (CLAUDE.md, Git Hooks).
#
# Per target, never add_compile_options(): a directory-wide flag would also
# reach Catch2's own library, which FetchContent builds in this tree, and the
# point is to hold OUR code at zero, not to inherit other projects' warnings.
# (Their headers, included from our code, do still see the flags. Measured with
# GCC 15.2 at the commit that added this: Catch2, nlohmann/json and nanobind
# headers produce no warning under them, so nothing is re-declared SYSTEM.)
# A new target needs the call too -- .githooks/tidy-probe.sh fails on any
# first-party compile command without the flags, so forgetting it is caught.
#
# No -Werror, deliberately. Two reasons, the second measured:
#  - It would turn the next compiler release's new -Wall member into a build
#    that does not compile, on a user's machine as readily as ours.
#  - It breaks clang-tidy. With -Werror in compile_commands.json every
#    clang-diagnostic finding becomes a compiler error, clang-tidy exits 1, and
#    the run reports a configuration fault instead of the finding.
# The checks are instead clang-tidy over the changed files (clang's view of
# these flags) and a read of the build's own output (GCC's view -- at #171 GCC
# reported two -Wrange-loop-construct that clang does not, so clang-tidy alone
# is not enough). Since 2026-10-14 no hook runs either: both are checked by
# hand before a push (dev/git-hooks.md). A compiler upgrade can add warnings
# to fix before a push -- never break a user's build.
#
# Only flags both compilers know belong here: clang-tidy parses this command
# line, and a GCC-only -W option would make every TU report
# clang-diagnostic-unknown-warning-option.
set(CBLS_WARNING_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(CBLS_WARNING_FLAGS -Wall -Wextra)
endif()
function(cbls_enable_warnings target)
    target_compile_options(${target} PRIVATE ${CBLS_WARNING_FLAGS})
endfunction()

# Library. STATIC whatever BUILD_SHARED_LIBS says: a shared libcbls would need a
# SOVERSION and a symbol-visibility policy, and has neither (#447).
add_library(cbls_lib STATIC
    src/dag.cpp
    src/dag_ops.cpp
    src/model.cpp
    src/expr.cpp
    src/violation.cpp
    src/moves.cpp
    src/move_generator.cpp
    src/structural_batch.cpp
    src/randomize.cpp
    src/bound_propagation.cpp
    src/feasibility_jump.cpp
    src/linear_jump.cpp
    src/domain_propagation.cpp
    src/dag_propagation.cpp
    src/fpr.cpp
    src/fpr_batch.cpp
    src/search.cpp
    src/counters.cpp
    src/tracer.cpp
    src/lns.cpp
    src/pool.cpp
    src/inner_solver.cpp
    src/nlp_polish.cpp
    src/io.cpp
    src/io/mps_reader.cpp
    src/io/solu_reader.cpp
    src/io/mps_to_model.cpp
    src/io/nl_reader.cpp
    src/io/nl_to_model.cpp
    src/formatter.cpp
    src/verify.cpp
)
target_include_directories(cbls_lib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
set_target_properties(cbls_lib PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME cbls
    EXPORT_NAME cbls
)
# The headers are C++17; CMAKE_CXX_STANDARD above does not reach a consumer.
target_compile_features(cbls_lib PUBLIC cxx_std_17)
# One name for consumers, whether cbls comes from find_package or from
# add_subdirectory/FetchContent (#447).
add_library(cbls::cbls ALIAS cbls_lib)
# Link json headers privately (interface lib, so use target_include_directories instead)
target_include_directories(cbls_lib PRIVATE ${json_SOURCE_DIR}/include)
target_link_libraries(cbls_lib PRIVATE Threads::Threads ZLIB::ZLIB)
cbls_enable_warnings(cbls_lib)
if(CBLS_USE_BZIP2)
    target_compile_definitions(cbls_lib PRIVATE CBLS_HAS_BZIP2)
    target_link_libraries(cbls_lib PRIVATE BZip2::BZip2)
endif()

# CLI executable
add_executable(cbls_cli src/cli.cpp)
target_link_libraries(cbls_cli PRIVATE cbls_lib)
cbls_enable_warnings(cbls_cli)
set_target_properties(cbls_cli PROPERTIES OUTPUT_NAME cbls)

# Install. Off by default under add_subdirectory/FetchContent, so a parent's
# install does not ship cbls; a parent that installs and exports its own target
# linking cbls::cbls turns it on (#447).
option(CBLS_INSTALL "Generate cbls's install rules" ${CBLS_IS_TOP_LEVEL})
if(CBLS_INSTALL)
    include(GNUInstallDirs)
    install(TARGETS cbls_lib EXPORT cblsTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(TARGETS cbls_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(DIRECTORY include/cbls DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT cblsTargets
        FILE cblsTargets.cmake
        NAMESPACE cbls::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cbls
    )

    include(CMakePackageConfigHelpers)
    configure_package_config_file(cmake/cblsConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/cblsConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cbls)
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/cblsConfigVersion.cmake
        COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cblsConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/cblsConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cbls)
endif()

# C++ tests
option(CBLS_BUILD_TESTS "Build C++ tests" ${CBLS_IS_TOP_LEVEL})
if(CBLS_BUILD_TESTS)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.5.2
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(Catch2)
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
    include(CTest)
    add_subdirectory(tests)
    cbls_enable_warnings(cbls_tests)

    # The clang-tidy gate probe (issue #171). Its source is deliberately not
    # warning-clean, so an ordinary build leaves it out (EXCLUDE_FROM_ALL); the
    # target exists so the probe has a real entry in compile_commands.json,
    # with the same flags as every other first-party target.
    add_library(cbls_tidy_probe STATIC EXCLUDE_FROM_ALL
        .githooks/tidy-probe/incomplete_switch.cpp)
    cbls_enable_warnings(cbls_tidy_probe)
    # Only the pinned copy: a system clang-tidy of another vintage merges a
    # different default set and rejects keys this .clang-tidy uses. Without it
    # the probe still checks the compile flags, then exits 77, and ctest
    # reports it Skipped, not Passed.
    #
    # This tree's own .venv first, then the main checkout's (issue #370):
    # pre-push builds in a fresh `git worktree add`, which has no .venv, and
    # NO_DEFAULT_PATH keeps the PATH pre-push sets up out of the search. The
    # main checkout is the parent of git's common dir when that is a `.git`
    # (pre-push's test for its second tools entry). Only the main checkout:
    # CMake cannot see which linked worktree a push came from, so a push from
    # one with its own .venv, where the main checkout has none, still skips.
    set(_cbls_tidy_hints "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin")
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" rev-parse --git-common-dir
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE _cbls_git_common
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _cbls_git_rc
            ERROR_QUIET)
    endif()
    if(GIT_FOUND AND _cbls_git_rc EQUAL 0 AND _cbls_git_common)
        get_filename_component(_cbls_git_common "${_cbls_git_common}" ABSOLUTE
            BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        get_filename_component(_cbls_git_common_name "${_cbls_git_common}" NAME)
        get_filename_component(_cbls_main_checkout "${_cbls_git_common}" DIRECTORY)
        # The probe script there proves the repo is this project, not an
        # enclosing one (a tarball unpacked under a git-managed $HOME).
        if(_cbls_git_common_name STREQUAL ".git"
           AND EXISTS "${_cbls_main_checkout}/.githooks/tidy-probe.sh")
            list(APPEND _cbls_tidy_hints "${_cbls_main_checkout}/.venv/bin")
        endif()
    endif()
    find_program(CBLS_CLANG_TIDY clang-tidy
        HINTS ${_cbls_tidy_hints} NO_DEFAULT_PATH)
    message(STATUS "clang_tidy_gate_probe: clang-tidy ${CBLS_CLANG_TIDY}")
    add_test(NAME clang_tidy_gate_probe
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/.githooks/tidy-probe.sh"
                "${CBLS_CLANG_TIDY}" "${CMAKE_BINARY_DIR}")
    set_tests_properties(clang_tidy_gate_probe PROPERTIES SKIP_RETURN_CODE 77)
    # gate-lib.sh's compile-command filters, the probe's skip/fail contract
    # and pre-commit's choice of Python tools, on synthetic input -- a filter
    # that matches nothing makes the probe pass.
    add_test(NAME gate_lib_shell_test
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/.githooks/tests/gate-lib-test.sh"
                "${CMAKE_BINARY_DIR}")

    # A downstream project builds and links cbls::cbls from the installed tree
    # and from add_subdirectory (#447, tests/consumer/). Each configures and
    # builds a project of its own, hence slow, and two of ctest's -j slots for
    # the inner build's two jobs.
    set(_cbls_consumer_link "")
    if(CBLS_SANITIZE)
        set(_cbls_consumer_link "-fsanitize=${CBLS_SANITIZE_FLAGS}")
    endif()
    foreach(_mode find_package add_subdirectory)
        if(_mode STREQUAL "find_package" AND NOT CBLS_INSTALL)
            continue()  # nothing to install
        endif()
        add_test(NAME consumer_${_mode}
            COMMAND "${CMAKE_COMMAND}" -DMODE=${_mode}
                    "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
                    "-DBUILD_DIR=${PROJECT_BINARY_DIR}"
                    "-DWORK_DIR=${PROJECT_BINARY_DIR}/consumer/${_mode}"
                    "-DCXX=${CMAKE_CXX_COMPILER}"
                    "-DJSON_SOURCE_DIR=${json_SOURCE_DIR}" -DJOBS=2
                    "-DCONFIG=$<CONFIG>" "-DLINK_FLAGS=${_cbls_consumer_link}"
                    "-DGENERATOR=${CMAKE_GENERATOR}"
                    "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
                    "-DCXX_FLAGS=${CMAKE_CXX_FLAGS}"
                    -P "${PROJECT_SOURCE_DIR}/tests/consumer/run.cmake")
        set_tests_properties(consumer_${_mode}
            PROPERTIES LABELS "slow" PROCESSORS 2 TIMEOUT 900)
    endforeach()

    # The documentation site builds warning-free (docs_build, label `docs`,
    # #466): the docs workflow's build, `-W` included; `-E` re-reads every page,
    # so a warning in one that did not change is not lost to Sphinx's cache.
    # Registered when configure finds doxygen and a Python (the build fence's
    # Python_EXECUTABLE, else a .venv's as for clang-tidy above) with the `docs`
    # group; a warning otherwise, since the gate installs nothing.
    find_program(CBLS_DOXYGEN doxygen)
    if(Python_EXECUTABLE)
        set(_cbls_docs_python "${Python_EXECUTABLE}")
    else()
        find_program(CBLS_DOCS_PYTHON python HINTS ${_cbls_tidy_hints} NO_DEFAULT_PATH)
        set(_cbls_docs_python "${CBLS_DOCS_PYTHON}")
    endif()
    set(_cbls_docs_ok 1)
    if(CBLS_DOXYGEN AND _cbls_docs_python)
        execute_process(COMMAND "${_cbls_docs_python}" -c
            "import breathe, furo, myst_parser, autoapi, sphinx, sphinx_llms_txt, sphinxext.opengraph"
            RESULT_VARIABLE _cbls_docs_ok OUTPUT_QUIET ERROR_QUIET)
    endif()
    if(_cbls_docs_ok EQUAL 0)
        add_test(NAME docs_build
            COMMAND "${_cbls_docs_python}" -m sphinx -W -E -q -b html
                "${PROJECT_SOURCE_DIR}/docs" "${PROJECT_BINARY_DIR}/docs/html")
        set_tests_properties(docs_build PROPERTIES
            LABELS docs
            ENVIRONMENT "CBLS_DOXYGEN=${CBLS_DOXYGEN};CBLS_DOXYGEN_OUT=${PROJECT_BINARY_DIR}/docs/doxygen")
    else()
        message(WARNING "No doxygen, or no Python with the docs group, found: "
                        "docs_build is not registered, so the gate skips the "
                        "Sphinx build of docs/. Install doxygen (brew or apt "
                        "install doxygen), and the group with: uv sync --extra "
                        "dev --extra benchmarks")
    endif()
endif()

# Examples
option(CBLS_BUILD_EXAMPLES "Build examples" ${CBLS_IS_TOP_LEVEL})
if(CBLS_BUILD_EXAMPLES)
    add_executable(cbls_simple examples/simple.cpp)
    target_link_libraries(cbls_simple PRIVATE cbls_lib)
    cbls_enable_warnings(cbls_simple)

    # The C++ versions of the example programs the quick reference and the
    # modelling page link (#470, #492); each runs in example_<name>.
    foreach(_example minlplib mip cvrp)
        add_executable(cbls_example_${_example} examples/${_example}.cpp)
        target_link_libraries(cbls_example_${_example} PRIVATE cbls_lib)
        cbls_enable_warnings(cbls_example_${_example})
    endforeach()
    if(CBLS_BUILD_TESTS)
        add_test(NAME example_minlplib
            COMMAND cbls_example_minlplib benchmarks/instances/minlplib/st_e38.nl
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
        add_test(NAME example_mip
            COMMAND cbls_example_mip benchmarks/instances/miplib-fj/neos5.mps.gz
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
        add_test(NAME example_cvrp
            COMMAND cbls_example_cvrp benchmarks/instances/cvrp/X/X-n115-k10.vrp
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
        # Each exits nonzero unless the point is feasible and verifies; a
        # PASS_REGULAR_EXPRESSION would make ctest ignore that exit status.
        # Each solves for 2 s (cvrp 5 s); the timeout catches one that ignores
        # its limit.
        set_tests_properties(example_minlplib example_mip example_cvrp PROPERTIES TIMEOUT 60)
    endif()
endif()

# Benchmarks
option(CBLS_BUILD_BENCHMARKS "Build benchmarks" ${CBLS_IS_TOP_LEVEL})
if(CBLS_BUILD_BENCHMARKS)
    add_executable(cbls_uc_chped benchmarks/uc-chped/uc_chped.cpp)
    target_link_libraries(cbls_uc_chped PRIVATE cbls_lib)
    cbls_enable_warnings(cbls_uc_chped)
    target_include_directories(cbls_uc_chped PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${json_SOURCE_DIR}/include)
    # The runner refuses to write a published artifact from a binary that is not
    # the engine anyone runs (#146), and it can only see its own build through
    # these: the configuration, and the same if() that turns instrumentation on
    # above.
    target_compile_definitions(cbls_uc_chped PRIVATE CBLS_RUNNER_BUILD_TYPE="$<CONFIG>")
    if(CBLS_SANITIZE OR CBLS_PROFILE)
        target_compile_definitions(cbls_uc_chped PRIVATE CBLS_INSTRUMENTED_BUILD)
    endif()

    add_executable(cbls_minlplib benchmarks/minlplib/minlplib.cpp)
    target_link_libraries(cbls_minlplib PRIVATE cbls_lib)
    cbls_enable_warnings(cbls_minlplib)
    # json for benchmarks/mipfeas/worker_accounting.h (--threads, #262).
    target_include_directories(cbls_minlplib PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${json_SOURCE_DIR}/include)
    # #283's per-instance status: read + model each NL file, no solve
    # (benchmarks/instances/minlplib/status.py runs it).
    add_executable(cbls_minlplib_nl_check benchmarks/minlplib/nl_check.cpp)
    target_link_libraries(cbls_minlplib_nl_check PRIVATE cbls_lib)
    cbls_enable_warnings(cbls_minlplib_nl_check)
    target_include_directories(cbls_minlplib_nl_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(cbls_setcover benchmarks/setcover/setcover.cpp)
    target_link_libraries(cbls_setcover PRIVATE cbls_lib)
    cbls_enable_warnings(cbls_setcover)
    target_include_directories(cbls_setcover PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(cbls_mipfeas benchmarks/mipfeas/mipfeas.cpp)
    target_link_libraries(cbls_mipfeas PRIVATE cbls_lib)
    cbls_enable_warnings(cbls_mipfeas)
    target_include_directories(cbls_mipfeas PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${json_SOURCE_DIR}/include)

    # CVRP on the CVRPLIB X set, the worked example for List variables (#197).
    add_executable(cbls_cvrp benchmarks/cvrp/cvrp.cpp)
    target_link_libraries(cbls_cvrp PRIVATE cbls_lib)
    cbls_enable_warnings(cbls_cvrp)
    target_include_directories(cbls_cvrp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${json_SOURCE_DIR}/include)

    # SCIP's incumbent trajectory on a pinned SCIP build (#442,
    # benchmarks/common/scip_driver/README.md). Off unless CBLS_SCIP_DIR names
    # that build's prefix, so the gate needs no SCIP.
    set(CBLS_SCIP_DIR "" CACHE PATH "Prefix of the pinned SCIP build for cbls_scip_traj (empty: off)")
    if(CBLS_SCIP_DIR)
        find_package(SCIP CONFIG REQUIRED PATHS "${CBLS_SCIP_DIR}" NO_DEFAULT_PATH)
        file(STRINGS benchmarks/common/scip_driver/SCIP_COMMIT CBLS_SCIP_PINNED_COMMIT LIMIT_COUNT 1)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/common/scip_driver/SCIP_COMMIT)
        add_executable(cbls_scip_traj benchmarks/common/scip_driver/cbls_scip_traj.cpp)
        target_link_libraries(cbls_scip_traj PRIVATE SCIP::SCIP)
        cbls_enable_warnings(cbls_scip_traj)
        target_include_directories(cbls_scip_traj PRIVATE ${json_SOURCE_DIR}/include)
        target_compile_definitions(cbls_scip_traj PRIVATE
            CBLS_SCIP_PINNED_COMMIT="${CBLS_SCIP_PINNED_COMMIT}")
    endif()
endif()

# Python bindings (optional)
option(CBLS_BUILD_PYTHON "Build Python bindings" OFF)
if(CBLS_BUILD_PYTHON)
    add_subdirectory(python)
    # python/CMakeLists.txt degrades to no module when Python or nanobind is
    # missing, so the target may not exist.
    if(TARGET _cbls_core)
        cbls_enable_warnings(_cbls_core)
    endif()
endif()
