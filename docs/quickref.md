# Quick reference

How to call cbls, as a command or a library, and what it prints.

## Terminal

```bash
# Install for Python: import cbls, and the cbls command (needs a C++17 compiler and zlib)
pip install git+https://github.com/spoorendonk/cbls
# or from a clone
pip install .

# Build the C++ CLI, ./build/cbls, from a clone
git clone https://github.com/spoorendonk/cbls && cd cbls
cmake -B build
cmake --build build -j4

# Solve a file: .cbls with either command, .mps, .mps.gz and .nl with the Python one
cbls examples/simple.cbls --time-limit 1
./build/cbls examples/simple.cbls --time-limit 1 --threads 1 --format jsonl

# Every option and default, and the exit status (also the Options page)
cbls --help
python -m cbls --help
./build/cbls --help
```

- **Output.** `--format human`: progress rows (`*` on a new best), then `Status:`, `Objective:`, `Time:` and `Solution:` lines. `--format jsonl`: one JSON object per line, `start`, `progress`, then `result` with `status`, `feasible`, `objective` (null when none), `termination`, `time`, `iterations` and `solution`.
- **Exit status.** 0 when a feasible point was found; 1 when not, and on a bad argument or model file (the message on stderr).

## Python

```python
import cbls

# Build a model and solve it, any option as a keyword
m = cbls.Model()
x, y = m.Int(0, 10, "x"), m.Float(0, 10, "y")
m.add_constraint(x + y >= 3)
m.minimize(x * x + y)
m.close()
result = cbls.solve(m, time_limit=1, seed=42, threads=1)
print(result.feasible, result.objective, result.value(x))

# Load a file, one loader per format (paths from a clone's root)
model = cbls.load_model("examples/simple.cbls")
# model = cbls.mps_to_model(cbls.read_mps("a.mps.gz")).model
# model = cbls.nl_to_model(cbls.read_nl("a.nl")).model
```

## C++

Link the target `cbls::cbls`: the [C++ reference](cpp.md#using-it-from-cmake) has the CMake file.

Reference: [C++](cpp.md), [Python](https://spoorendonk.dk/cbls/autoapi/cbls/index.html); all the docs as text: <https://spoorendonk.dk/cbls/llms.txt>, <https://spoorendonk.dk/cbls/llms-full.txt>.
