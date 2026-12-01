# cbls

% The README from its subtitle on: the site has its own logo and title.

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- docs:start -->
:end-before: <!-- figure:start -->
```

% Drawn by figures/make_method.py; one copy per colour mode, in place of the
% README's <picture>, which Sphinx cannot take.

```{figure} figures/method-light.svg
:figclass: only-light
:align: center
:width: 100%
:alt: Left, a small model as an expression DAG, with the cone one variable move re-evaluates highlighted. Right, the search loop of batches, feasibility checks and kicks.

Left: a model's expression DAG; moving `y` re-evaluates the amber nodes only.
Right: the search loop, with the steps a solve runs only when asked.
```

```{figure} figures/method-dark.svg
:figclass: only-dark
:align: center
:width: 100%
:alt: Left, a small model as an expression DAG, with the cone one variable move re-evaluates highlighted. Right, the search loop of batches, feasibility checks and kicks.

Left: a model's expression DAG; moving `y` re-evaluates the amber nodes only.
Right: the search loop, with the steps a solve runs only when asked.
```

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- figure:end -->
```

```{toctree}
:hidden:

Quick reference <quickref>
Options <options>
Results <results>
Method <method>
uc-chped
examples/modelling
examples/minlplib
examples/mip
examples/cvrp
C++ reference <cpp>
Inner-solver hooks <inner-solver-hooks>
Python reference <autoapi/cbls/index>
```
