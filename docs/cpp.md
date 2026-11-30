# C++ reference

The supported part of the C++ library, in namespace `cbls`: what
`<cbls/cbls.h>` brings in, plus `<cbls/io_nl.h>` for AMPL `.nl` models (README,
[Use from C++](index.md#use-from-c)). Link `cbls::cbls`. This page has the main
entry point of each concept and links the headers that declare the rest. What
else `<cbls/cbls.h>` brings in (the DAG, the violation manager, the moves) is
documented in its headers. Headers outside that set, such as
`structural_batch.h` and `arg_parse.h`, serve this repository's runners and
tests.

## Model

`Model` builds variables, expressions and constraints.
[`model.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/model.h)
also declares `ListPartition` and `Cover`, for Lists that partition a ground
set.

```{doxygenclass} cbls::Model
```

### Expression functions

An `Expr` composes with the arithmetic and comparison operators (equality and
inequality are the members `eq` and `neq`), and with
`sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`, `pow`, `min`, `max`,
`if_then_else`, `ceil`, `floor`, `round` and `element` (a table lookup, by one
index or by row and column), declared in
[`expr.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/expr.h).

## Solving

`solve` runs one search, under a `SearchConfig`, and returns a `SearchResult`.
[`search.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/search.h)
also declares `TerminationReason`, `WorkerFailure`, and the `SolveCallback` that
receives a `SolveProgress`.
[`stop.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/stop.h)
has `StopToken` and `StopRef`, to stop a solve from outside.

```{doxygenfunction} cbls::solve
```

```{doxygenstruct} cbls::SearchConfig
```

```{doxygenstruct} cbls::SearchResult
```

## Portfolio

`ParallelSearch` runs the search on several threads. `ParallelConfig` is beside
it in
[`pool.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/pool.h).

```{doxygenclass} cbls::ParallelSearch
```

## Extension points

The hooks that `solve`, `SearchConfig` and the portfolio take:

| Type | What it extends | Header |
|---|---|---|
| `InnerSolverHook`, `FloatIntensifyHook` | an inner solver run on the search's incumbents | [`inner_solver.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/inner_solver.h) |
| `LNS` | large neighbourhood search | [`lns.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/lns.h) |
| `MoveGenerator`, `MoveContext`, `NeighbourList` | extra moves | [`move_generator.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/move_generator.h) |
| `Tracer` | a record of the search | [`tracer.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/tracer.h) |
| `ExecutorRef` | the caller's thread pool for the portfolio | [`executor.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/executor.h) |

```{doxygenclass} cbls::InnerSolverHook
```

## Model files

`save_model` and `load_model` write and read `.cbls` files, each by path or by
stream, declared in
[`io.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/io.h).

```{doxygenfunction} cbls::load_model(const std::string &path)
```

### MPS

`mps_to_model(read_mps(path))` gives a model. They and `MpsProblem`,
`MpsToModelOptions` and `MpsToModelResult` are in
[`io_mps.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/io_mps.h).

```{doxygenfunction} cbls::mps_to_model
```

### AMPL `.nl`

`nl_to_model(read_nl(path))` gives a model, and `parse_nl` parses an
already-loaded buffer, text or binary. They and
`NlProblem`, `NlToModelOptions` and `NlToModelResult` are in
[`io_nl.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/io_nl.h).

```{doxygenfunction} cbls::nl_to_model
```

## Checking a solution

`verify_model` re-checks the point a model is left at and returns a
`VerifyResult` of `VerifyError`s, from
[`verify.h`](https://github.com/spoorendonk/cbls/blob/main/include/cbls/verify.h).

```{doxygenfunction} cbls::verify_model
```
