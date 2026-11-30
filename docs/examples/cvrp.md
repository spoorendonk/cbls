# CVRP: routes as `List` variables

A capacitated vehicle routing problem: vehicles leave one depot, each customer
has a demand and is visited by exactly one vehicle, no vehicle carries more than
its capacity, and the total route length is minimised. Each route is one `List`,
an ordered sequence of distinct customers, and the Lists partition the customers.
Below, `n` is the number of customers, `fleet` the number of routes and
`capacity` a `model.constant(...)`. `demand`, `from_depot` and `to_depot` are
NumPy arrays of length `n`, and `between` is `n` by `n`, all indexed by customer
`0..n-1`, without the depot:

```python
routes = [model.list_var(n, 0, n, cbls.ListInit.Empty, f"route{r}") for r in range(fleet)]
model.add_list_partition(routes, cbls.Cover.Exact)
lengths = []
for route in routes:
    model.add_constraint(model.leq(model.lambda_table_sum(route, demand), capacity))
    lengths.append(model.pair_table_sum(route, between, head=from_depot, tail=to_depot))
model.minimize(model.sum(lengths))
model.close()
```

The whole programs read the instance, solve it and verify the routes
independently of the model:
[`examples/cvrp.py`](https://github.com/spoorendonk/cbls/blob/main/examples/cvrp.py)
and
[`examples/cvrp.cpp`](https://github.com/spoorendonk/cbls/blob/main/examples/cvrp.cpp).
The test suite runs both.

- **The partition** is an invariant, not a penalised constraint: the search
  starts from a random complete partition (the Lists' `ListInit` is ignored) and
  its moves keep it complete.
- **Capacity and length:** `lambda_table_sum` adds the demands of a route's
  elements. `pair_table_sum` adds the distances between consecutive customers,
  and its head and tail terms the legs from and to the depot. An empty route
  costs 0. C++ has `lambda_sum` and `pair_lambda_sum`, which take callables.
- **The fleet** is the fewest vehicles the total demand needs plus 3; the search
  may leave routes empty.
- **The routes** are in Python's `result.elements` by variable id (a List handle
  `h` is variable `-(h + 1)`), and in C++ in
  `model.var(handle_to_var_id(h)).elements`. Element `e` is node `e + 1`.
- **`feasible`** means every route is within capacity. It says nothing about
  optimality: cbls has no lower bound.

## Run it

The instance is
[`X-n115-k10`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/instances/cvrp/X/X-n115-k10.vrp)
from CVRPLIB's X set (Uchoa et al. 2017), with 114 customers. From a checkout,
with the module and NumPy installed (`pip install . numpy`) or, in C++, with the
example built:

```sh
python examples/cvrp.py benchmarks/instances/cvrp/X/X-n115-k10.vrp
cmake -B build
cmake --build build --target cbls_example_cvrp
build/cbls_example_cvrp benchmarks/instances/cvrp/X/X-n115-k10.vrp
```

Both solve for 5 s on one thread with seed 1, with routing moves that pair a
customer with one of its 20 nearest (`nearest_neighbours`), and LNS with a
destroy fraction of 0.2. The C++ model reads the data
through callables rather than tables, so its routes need not match Python's, and
the solve stops on wall-clock time, so either can differ from run to run.

## Where cbls stands

This is a worked example of `List` variables, not a benchmark result: **no
`List` result is published**. CVRP is the model `List` will be measured on, and
until that campaign reports, there is no evidence on how cbls compares with a
routing solver here (README,
[Known limitations](https://github.com/spoorendonk/cbls#known-limitations)).
For a CVRP itself, a dedicated routing solver is the tool to reach for. The
[benchmark runner](https://github.com/spoorendonk/cbls/tree/main/benchmarks/cvrp)
builds the same model in C++.
