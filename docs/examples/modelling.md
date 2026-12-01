# Modelling: lot sizing and a tour

Two small models in Python. The test suite runs both blocks as written.

## Lot sizing with set-up costs

Bools and Ints with constraints: make at least 60 units on three machines, each
with capacity 40, a unit cost and a set-up cost paid when it runs.

```python
import cbls

m = cbls.Model()
cost, setup = [4, 3, 5], [20, 30, 10]
on = [m.Bool() for _ in cost]
n = [m.Int(0, 40) for _ in cost]
for i in range(3):
    m.add_constraint(n[i] <= 40 * on[i])
m.add_constraint(sum(n) >= 60)
m.minimize(sum(c * a + f * b for c, a, f, b in zip(cost, n, setup, on)))
m.close()

result = cbls.solve(m, time_limit=1)
print(result.objective, [result.value(a) for a in n])
```

## A tour as one List variable

A permutation as one `List` variable: the shortest closed tour of 12 points. It
needs NumPy, which cbls does not install (`pip install numpy`).

```python
import cbls
import numpy as np

xy = np.random.default_rng(1).random((12, 2))
dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
m = cbls.Model()
tour = m.List(12)
m.minimize(m.pair_table_sum(tour.handle, dist, cyclic=True))
m.close()

result = cbls.solve(m, time_limit=1)
print(result.objective, result.elements[0])
```
