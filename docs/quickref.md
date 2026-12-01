# Quick reference

```bash
# Install for Python: import cbls, and the cbls command (Python 3.12+, CMake 3.15+, a C++17 compiler, zlib)
pip install git+https://github.com/spoorendonk/cbls
pip install .                       # from a checkout

# Build the C++ CLI: ./build/cbls
cmake -B build
cmake --build build -j4

# Solve a file
cbls examples/simple.cbls --time-limit 1
./build/cbls examples/simple.cbls --time-limit 1 --format jsonl

# Options and defaults
cbls --help
python -m cbls --help
```

```python
import cbls

model = cbls.load_model("examples/simple.cbls")  # .cbls
# model = cbls.mps_to_model(cbls.read_mps("a.mps.gz")).model
# model = cbls.nl_to_model(cbls.read_nl("a.nl")).model
result = cbls.solve(model, time_limit=1, threads=1)
print(result.feasible, result.objective, result.values)
```

```cmake
# From an install (cmake --install build)
find_package(cbls 0.1 CONFIG REQUIRED)
# Or fetched with the project
include(FetchContent)
FetchContent_Declare(cbls
    GIT_REPOSITORY https://github.com/spoorendonk/cbls.git
    GIT_TAG main)  # pin a commit
FetchContent_MakeAvailable(cbls)
target_link_libraries(my_app PRIVATE cbls::cbls)
```

- **Output (`--format human`).** A header, one progress row per new best and about one a second (`*` on a new best), then `Status:`, `Objective:`, `Time:` and `Solution:` lines.
- **Output (`--format jsonl`).** One JSON object per line: `start`, `progress`, then `result` with `status`, `feasible`, `objective` (null when none), `termination`, `time`, `iterations` and `solution`.
- **Exit status.** 0 when a feasible point was found; 1 when not, and on a bad argument or model file (the message on stderr).
- **`.cbls`.** cbls's JSONL model: one variable, node, constraint or objective per line ([example](https://github.com/spoorendonk/cbls/blob/main/examples/simple.cbls)); `cbls.load_model`, both CLIs.
- **`.mps`, `.mps.gz`.** MPS ([reader](https://github.com/spoorendonk/cbls/blob/main/include/cbls/io_mps.h)); `cbls.mps_to_model(cbls.read_mps(path)).model`, the Python `cbls` only.
- **`.nl`.** AMPL's `.nl` ([spec](https://ampl.github.io/nlwrite.pdf)); `cbls.nl_to_model(cbls.read_nl(path)).model`, the Python `cbls` only.
- **`cbls.solve`** leaves the model at the best point found.
- **Silent: no build type as a subproject.** A top-level build defaults to Release; under FetchContent or `add_subdirectory` an unset `CMAKE_BUILD_TYPE` compiles cbls unoptimised.
- **Silent: two `cbls` commands.** The pip-installed one and the CMake-installed one share a name; the first on `PATH` wins, and only the pip one reads MPS and `.nl`.
- **Silent: a version range.** The library is static and 0.x: no source or ABI compatibility between releases.

[Options](https://spoorendonk.dk/cbls/options.html) · [Results](results.md) · [Method](https://spoorendonk.dk/cbls/method.html) · [C++ reference](cpp.md) · [Python reference](https://spoorendonk.dk/cbls/autoapi/cbls/index.html) · all pages as text: <https://spoorendonk.dk/cbls/llms.txt>, <https://spoorendonk.dk/cbls/llms-full.txt>
