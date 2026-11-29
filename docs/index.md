```{include} ../README.md
:relative-docs: docs/
:relative-images:
:end-before: <!-- docs/index.md puts the docs site's problem figure here. -->
```

% Drawn by figures/make_schedule.py from a cbls solve; one copy per colour mode.

```{figure} figures/schedule-light.svg
:figclass: only-light
:align: center
:width: 560px
:alt: Bands of generator output stacked hour by hour, rising to a midday peak and falling again, under a dashed step line of committed capacity.

The unit commitment cbls finds for Pedroso et al.'s `ucp13` over 24 hours.
Each band is one generator's output, stacked to meet the hourly demand
exactly. The dashed line is the committed capacity, which must also cover a
spinning reserve.
```

```{figure} figures/schedule-dark.svg
:figclass: only-dark
:align: center
:width: 560px
:alt: Bands of generator output stacked hour by hour, rising to a midday peak and falling again, under a dashed step line of committed capacity.

The unit commitment cbls finds for Pedroso et al.'s `ucp13` over 24 hours.
Each band is one generator's output, stacked to meet the hourly demand
exactly. The dashed line is the committed capacity, which must also cover a
spinning reserve.
```

The leading example is [unit commitment with valve-point costs](uc-chped.md).
Each generator's fuel cost carries a term `|d·sin(e·(Pmin − P))|`, drawn in the
logo. The cost is then non-convex and non-smooth, which CP-SAT cannot state.
The page solves Pedroso et al.'s published formulation and compares cbls with
SCIP on it.

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- docs/index.md puts the docs site's problem figure here. -->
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
