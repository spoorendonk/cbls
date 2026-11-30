# CBLS

% The README's title and badges stay out: the docs badge links this site.

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- badges:end (docs/index.md starts here) -->
:end-before: <!-- method-figure:start
```

% Drawn by figures/make_method.py; one copy per colour mode, beside the README's
% own, which Sphinx cannot take.

```{figure} figures/method-light.svg
:figclass: only-light
:align: center
:width: 100%
:alt: Left, a small model as an expression DAG, with the cone one variable move re-evaluates highlighted. Right, the search loop of batches, feasibility checks and kicks.

Left: a model's expression DAG. Moving `y` re-evaluates the amber nodes only.
Right: the search loop, with the steps a solve runs only when asked.
```

```{figure} figures/method-dark.svg
:figclass: only-dark
:align: center
:width: 100%
:alt: Left, a small model as an expression DAG, with the cone one variable move re-evaluates highlighted. Right, the search loop of batches, feasibility checks and kicks.

Left: a model's expression DAG. Moving `y` re-evaluates the amber nodes only.
Right: the search loop, with the steps a solve runs only when asked.
```

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- method-figure:end -->
```

```{toctree}
:hidden:

uc-chped
results
cpp
autoapi/cbls/index
examples/minlplib
examples/mip
examples/cvrp
```
