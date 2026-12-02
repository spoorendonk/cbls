# UC-CHPED Model Fidelity Audit

Audits `benchmarks/uc-chped/uc_model.h`, its verifier and the instance data
against Pedroso, Kubo and Viana (2014), and decides what
`benchmarks/instances/uc-chped/comparison.csv` may claim (#73). Superseded
material (the SA engine's issues, the removed `reference_solve.py`) is in git
history; §2.8 and §4 say where.

## Verdict (TL;DR)

| Item | Verdict |
|------|---------|
| Formulation | **Matches the source.** Objective verbatim; start-up costs match (every start-up on these instances is cold in both, §7.4); reserve, minimum up and down times and dispatch limits match; neither has ramp rates (§1.7). |
| Demand | **`>=` by default, the source's `=` under `--demand-equality`** (§2.4). `>=` is a relaxation that leaves the three proven optima unchanged (§7.4). The published equal-time rows use `=`. |
| Instance data (§7) | **`ucp13` and `ucp40` identical to the source**, field by field; `ucp40` since #193, which corrected `P_max` of units 19-20 (500 to 550). An exact solve reproduces every proven optimum. |
| `ucp100`, `ucp200` | **This repository's construction** from the 40-unit data (§7.2); no published bounds. |
| Verifier (§3) | Checks the model as built, independently of the engine's `feasible` flag. `check_solutions.py` checks a solution against the source's `=` model from the instance file alone. |
| `comparison.csv` may claim | **A gap against Pedroso et al.'s Table 2 bounds for `ucp13` and `ucp40`** (§5). Each row records its feasibility tolerance and should carry a `--verify` verdict. |

## 1. Source formulation

Primary reference: J. P. Pedroso, M. Kubo, A. Viana,
*Unit commitment with valve-point loading effect*, DCC-2014-05 /
arXiv:1404.4944, 2014 (Pedroso 2014; sources in §7.1). The cost coefficients
trace back to:

- 13-unit: Sinha, Chakrabarti, Chattopadhyay,
  *Evolutionary programming techniques for economic load dispatch*,
  IEEE Trans. EC 7(1), 2003.
- 40-unit: Niu et al. Taipower system, also reused widely in the valve-point
  ED literature.
- UC parameters (`min_on`, `min_off`, `t_cold`, hot/cold startup, initial
  state) come from Kazarlis, Bakirtzis, Petridis,
  *A Genetic Algorithm Solution to the Unit Commitment Problem*,
  IEEE Trans. PWRS 11(1), 1996.

### 1.1 Decision variables

- `y[i,t] ∈ {0,1}` — commitment of unit `i` in period `t`.
- `P[i,t] ∈ [0, P_max_i]` — dispatch (continuous).

### 1.2 Objective

Minimise total cost = fuel cost + startup cost. Per-unit fuel cost when
committed:

```
F_i(P) = a_i + b_i·P + c_i·P^2 + |e_i · sin(f_i · (P_min_i − P))|
```

The valve-point terms `(e_i, f_i)` are stored as `(d, e)` here: `d` is the
amplitude and `e` the frequency (`benchmarks/instances/uc-chped/data.py`, the
model's `fuel_cost` and the verifier's `recompute_cost`).

Total fuel = `Σ_t Σ_i y[i,t] · F_i(P[i,t])`.

### 1.3 Startup cost

```
S_i(t) = a_hot_i  if unit was on within the last t_cold_i periods
       = a_cold_i otherwise
```

charged whenever `y[i,t]=1 ∧ y[i,t−1]=0` (and analogously against the
pre-horizon initial state). The paper's text leaves `t_cold = 0` open, but the
authors' `ucp_valve.py` forbids a hot start whenever `t_cold < min_off` or
`t_cold = 0`. Every Kazarlis unit has `t_cold < min_off`, so every startup on
these instances is cold, as in our model and verifier (§7.4).

### 1.4 Demand and spinning reserve

```
∀t: Σ_i P[i,t] = demand[t]
∀t: Σ_i P_max_i · y[i,t] ≥ demand[t] + reserve[t]
```

Demand is an **equality** in the source (paper §2; `ucp_valve.py`'s
`demand(t)` row). Our model and verifier use `≥` by default: a relaxation,
since a non-monotone valve-point cost can make overproduction cheaper. It
leaves the 1- and 3-period proven optima unchanged (§7.4).
`cbls_uc_chped --demand-equality` (#442) solves and verifies the source's `=`
instead (§2.4); the published equal-time rows use it. The SCIP references in
`pedroso/` keep the source's `=`.

The reserve constraint is *committed-capacity-based*, not dispatch-based: it
counts every committed unit's full capacity, not its current dispatch.

### 1.5 Min up / min down

```
y[i,t] = 1  ∧  y[i,t−1] = 0   ⇒   y[i,τ] = 1 for τ ∈ [t, t + min_on_i − 1]
y[i,t] = 0  ∧  y[i,t−1] = 1   ⇒   y[i,τ] = 0 for τ ∈ [t, t + min_off_i − 1]
```

The rolling-window form, as in Pedroso 2014. Initial condition: a unit that
starts the horizon ON for `n_init_i` periods must remain ON for
`max(0, min_on_i − n_init_i)` more periods, and symmetrically for OFF.

### 1.6 Dispatch limits

```
P_min_i · y[i,t] ≤ P[i,t] ≤ P_max_i · y[i,t]
```

### 1.7 Ramp rates — absent from the source

Standard UC formulations (Carrión & Arroyo 2006; Kazarlis 1996) include
ramp-rate limits. **Pedroso 2014 does not:** it states power balance, spinning
reserve, initial conditions and minimum up/down times only, and the authors'
instance code (`ucp_data.py`, §7.1) carries no ramp-rate fields. Our model is
ramp-free too, so the bounds quoted and the results measured describe the
same problem (#77, closed as not planned).

## 2. Our model — equation by equation

Source: `benchmarks/uc-chped/uc_model.h`, `build_uc_model`.

### 2.1 Variables (`make_variables`)

`y[u][t]` as a Bool, `p[u][t]` as a Float in `[0, P_max_u]`. Matches §1.1.

### 2.2 Fuel cost (`fuel_cost`)

`y · (a + b·p + c·p² + |d · sin(e · (P_min − p))|)`. Matches §1.2 verbatim.

### 2.3 Startup cost (`startup_cost`)

`su = max(0, y[t] − y[t−1])`, priced hot if the unit ran anywhere in the
`t_cold` periods before `t` (the pre-horizon periods read `y_prev`), cold
otherwise; with `t_cold = 0` the window is empty and the startup is cold. The
verifier (`was_recently_on`) prices the same way. Matches §1.3: every startup
on the shipped instances is cold (§7.4). The pre-horizon lookback reads
`y_prev` and ignores `n_init`, so an off unit with `n_init < t_cold` would start
cold here where it could start hot elsewhere; vacuous on these instances, where
every start is cold.

### 2.4 Demand (`add_market_constraints`, `add_demand_upper`)

`demand[t] − Σ_u p[u][t] ≤ 0`: `≥`, where the source has `=` (§1.4).

Opt-in `=` (`build_uc_model(inst, true)`, the runner's `--demand-equality`,
#442) adds `Σ_u p[u][t] − demand[t] ≤ 0` per period after every other row, so
the default model's rows, nodes and trajectory are unchanged. The verifier then
also rejects supply above demand by more than its tolerance, and the row's
`search_config` carries `demand=eq`, so `score.py` refuses to mix the two models.

### 2.5 Spinning reserve (`add_market_constraints`)

`demand[t] + reserve[t] − Σ_u P_max_u · y[u][t] ≤ 0`. Matches §1.4.

### 2.6 Dispatch limits and min up/down

- `add_dispatch_bounds`: `P_min_u · y − p ≤ 0` and `p − P_max_u · y ≤ 0`.
  Matches §1.6.
- `add_min_uptime`, `add_min_downtime`: the rolling windows of §1.5.
- `add_initial_conditions`: the remainders of §1.5.

### 2.7 Ramp rates — absent, matching the source

No ramp-rate constraint, as in the source (§1.7). **Not a deviation.**

### 2.8 Engine feasibility against the verifier

`FloatIntensifyHook` does not zero `p[u][t]` when `y[u][t]` flips to 0 (#32,
closed as not planned). The coupling `p − P_max · y ≤ 0` is a scored
constraint, so an engine-feasible point has `p ≤ 1e-6` wherever `y = 0`,
inside the verifier's `1e-4`; a probe at `6f9d419` (`ucp40`, `ucp100`, `ucp200`, horizons
1-24, five seeds, pre-#193 data; not `ucp13`) found 55 feasible rows and no verifier
rejection. A published row still carries a `--verify` verdict rather than the
engine's `feasible` flag alone. The SA-era issues #33-#36 are closed (git
history of this file before #492).

## 3. Verifier — what it checks

Source: `benchmarks/uc-chped/verify_uc_chped.h`. Default `tol = 1e-4`.

| # | Check | Source map | Faithful? |
|---|-------|------------|-----------|
| 1 | `y ∈ {0,1}` | §1.1 | yes |
| 2 | `P_min·y ≤ p ≤ P_max·y` | §1.6 | yes |
| 3 | `Σ_u p[u,t] ≥ demand[t]`; `=` under `--demand-equality` (§2.4) | §1.4 | yes |
| 4 | `Σ_u P_max_u · y[u,t] ≥ demand[t] + reserve[t]` | §1.4 | yes |
| 5 | min up rolling window | §1.5 | yes |
| 6 | min down rolling window | §1.5 | yes |
| 7 | initial on/off remainder | §1.5 | yes |
| 8 | objective recomputation: `Σ_t Σ_i y[i,t]·F_i(P[i,t]) + Σ S_i(t)` | §1.2, §1.3 | yes |

The verifier checks "what we said we built", which §1-§2 tie to the source.
`check_solutions.py` is the check against the source itself: it reads the
instance file alone and checks a solution against Pedroso et al.'s `=` model
at 1e-6.

## 4. The removed SCIP reference

`benchmarks/uc-chped/reference_solve.py` (removed; in git history) was a
50-segment piecewise-linear MIP on SCIP. It was not a bound in either
direction: `|sin|` has a cusp at every valve point, uniform breakpoints
straddle the cusps, and the chord error could reach 1.8 % of a 1-period `ucp13`
at 50 segments (worst case, §7.4); it also priced `t_cold = 0` startups hot. The SCIP
references in `pedroso/` replace it: Pedroso et al.'s own method, which
refines breakpoints until its bounds meet at the true cost, and SCIP's MINLP
with the true valve-point term.

## 5. Decision for `comparison.csv`

Pedroso et al.'s Table 2 bounds describe the same ramp-free problem (§1.7), on
the same `ucp13` and `ucp40` instances (§7), so "gap against Pedroso LB / UB"
is like for like for those two.

1. Every measured row records the feasibility tolerance it was produced at,
   plus the seed, the time budget and the engine commit
   (`benchmarks/uc-chped/uc_chped.cpp`, #103), so a row stays interpretable
   when an engine default moves.
2. `feasible` and `verified` are separate columns because they are separate
   tolerances: the engine's recorded `feas_tol`, against the verifier's own
   `1e-4` on its UC checks plus the `1e-6` of the `cbls::verify_model()` pass it
   runs first. `verified` is the column to trust, and a row that fails it
   publishes no objective and no gap.
3. The Pedroso numbers stay in the file as cited reference rows, re-emitted
   from each instance's `known_bounds` map; the generator refuses to write
   unless every rostered instance loaded.

## 6. Follow-up issues

All closed: #77 (ramps), #103 (the `comparison.csv` writer), #32-#36 (§2.8),
#148 and #193 (instance identity, §7), #194 (extended horizons).

## 7. Instance data — do we solve the published instances? (#148)

Sections 1-6 audit the *formulation*. This one audits the *instance data*: are
`ucp13` and `ucp40` the instances Table 2's bounds were computed on? It was
settled against the authors' own artefacts, not against the paper's prose.

### 7.1 Sources

§1's citation once gave a wrong title. The report at
<https://web.fc.up.pt/dcc/Pubs/TReports/TR14/dcc-2014-05.pdf> is
J. P. Pedroso, M. Kubo, A. Viana, *Unit commitment with valve-point loading
effect*, DCC-2014-05, also arXiv:1404.4944 (<https://arxiv.org/abs/1404.4944>,
v1 2014-04-19). That PDF URL returned 404 on 2026-10-02; the arXiv copy is
the one read here. Its Table 2 is the source of the ten bounds, which it gives
to two decimals (`ucp13` 1p 11701.28, 3p 38849.84; `ucp40` 1p 55644.79). The
paper says the data and programs are at its Internet page,
<http://www.dcc.fc.up.pt/~jpp/code/valve/>, which is still live and holds,
fetched 2026-10-02:

| File | Server date | Bytes | sha256 |
|---|---|---:|---|
| `ucp_data.py` (instance data, GPL-3) | 2013-12-09 | 36510 | `3d5b8f078550fea50c98a42389257db9f7cda891190a9676b43b29fcb18934c2` |
| `ucp_valve.py` (the solver, Gurobi) | 2013-12-09 | 17563 | `c1f6e8d9ba316c6291e0eab447a3df65a773adacb1c996a610f68c62d46d9104` |
| `RESULTS/ucp13-1.txt` | 2013-12-04 | — | `96660c8a6ede9671a32e29b22def1a5b0f04ee99835adc9198b338eaa19eea86` |
| `RESULTS/ucp13-3.txt` | 2013-12-04 | — | `bc35a0d0f259b53a6096539993e9f06357b20a824128c85548fba2fa91da3920` |
| `RESULTS/ucp40-1.txt` | 2013-12-04 | — | `e74c19e14cfc7637529605aa841d09c08d2ff0a5006e6c607b49535a9e8a7706` |
| `RESULTS/eld40-10500.txt` (fetched 2026-10-03, #193; cited, not loaded by the script) | — | 51985 | `d9b4abc16a696d52c0d7f3c410bcd8d288bd1b37798acca3ef39a9643b80c320` |

None of it is vendored (GPL, and the check needs it once). The script records
these hashes (`UPSTREAM_SHA256`) and refuses any `ucp_data.py` or log that
does not match them, so a revised upstream file cannot silently change the
comparison. The `RESULTS/` logs
are the runs behind Table 2: the last `CURRENT ERROR: LB UP` line of each of
the ten `ucp13`/`ucp40` logs carries that row's UB to the printed digits and
its LB to within 0.5 (on the multi-period rows the log's final bound differs
from the table's in the first or second decimal), and each log ends with the
final schedule (`y`, startups, dispatch).

### 7.2 Provenance, field by field

`instance_identity.py` (removed once #148 closed; `git show
047f2d4c:benchmarks/uc-chped/instance_identity.py`) loads `ucp_data.py` (a stub supplies
the one `gurobipy` name it imports, `multidict`) and compares every field of the
authors' `ucp13(24)` and `ucp40(24)` with ours, exactly:

| Field | `ucp13` | `ucp40` |
|---|---|---|
| `a b c`, valve `d e` (theirs `e f`), `P_min` | identical | identical |
| `P_max` | identical | identical since #193 (**units 19 and 20 were 500 here, 550 there**) |
| `y_prev`, `n_init`, `t_cold`, `min_on`, `min_off`, `a_hot`, `a_cold` | identical | identical |
| `demand`, `reserve` (24 periods) | identical | identical |

The **unit-parameter mapping** is the authors' own: `ucp_data.py` annotates
each `ucp13`/`ucp40` unit with its "corresp. in kazarlis" unit, and our
`_UCP13_MAP` and `i % 10` reproduce those annotations. The **demand and
reserve profiles** are the authors' tables verbatim.

`ucp40` takes its costs and limits from `CHPED_40UNIT` in
`benchmarks/uc-chped/chped_data.py`, which
had `P_max = 500` for units 19-20 until #193 set them to the source's 550. The
authors' `eld40` optimum at 10500 MW (their Table 1, 121412.53, `CHPED_40UNIT`'s
`known_optimum`) dispatches those units at 511.28 MW each
(`RESULTS/eld40-10500.txt`). `CHPED_40UNIT` is now field-identical to the
authors' `eld40()` as well. `ucp100`/`ucp200` inherit the same values through
their `i % 40` cycle; they and `extend_horizon()` are this repository's
construction.

### 7.3 The check

Three independent ways, on the three proven-optimum rows:

1. **Re-price the authors' schedules on our data.** Parse each log's final
   schedule, price it with our coefficients (startups cold, see 7.4), and check
   it against our constraints (dispatch limits, demand to the logs' 3-decimal
   print rounding, reserve, min up/down).
2. **Exact solve, no linearisation.** SCIP MINLP with the true
   `|d·sin(e·(P_min − P))|` term (SCIP handles `sin` by spatial
   branch-and-bound, so the bound is global), `limits/gap 0`, one thread, a
   600 s cap. The authors' demand row is an **equality** (paper §2 and
   `ucp_valve.py`); ours is `>=` (§1.4), so both were
   solved. Off units are kept out of the fuel term without a bilinear product:
   `p = 0` when off, and the valve auxiliary `v >= ±d·sin(…) − d·(1 − y)` can
   reach 0 because `|d·sin(…)| <= d`.
3. **The PWL reference of the time** (§4; `reference_solve.py`'s `solve_uc_scip`,
   unchanged) at 200 segments, four times the default.

As a control, 2 and 3 were also run on the **authors' own** `ucp40` (loaded from
`ucp_data.py`), which separates "our data differs" from "our method misses".

Machine: the shared 12-core box, other single-threaded jobs running.
PySCIPOpt 6.2.1, SCIP 10.0.2. Engine commit irrelevant (no CBLS solve);
branch commit of the script: see `git log 047f2d4c -- benchmarks/uc-chped/instance_identity.py`.

| Case | Table 2 | Re-priced authors' schedule | MINLP `=` | MINLP `>=` | PWL ref (200 seg) |
|---|---:|---:|---:|---:|---:|
| `ucp13` 1p | 11701.28 | 11701.285, feasible | **11701.280** (optimal, 0.5 s) | 11701.280 (bound 11701.280) | 11704.077 (8 s) |
| `ucp13` 3p | 38849.84 | 38849.872, feasible | **38849.841** (bound 38849.839) | 38849.841 (bound 38849.841) | 38784.832 (60 s) |
| `ucp40` 1p, ours before #193 | 55644.79 | 55644.848, **infeasible: reserve short by 31 MW** | **55704.724** (bound 55704.724) | 55704.724 (bound 55704.724) | 55458.427 (31 s) |
| `ucp40` 1p, authors' data | 55644.79 | 55644.848, feasible | **55644.793** (bound 55644.793) | 55644.793 (bound 55644.793) | 55434.648 (46 s) |
| `ucp40` 1p, ours after #193 | 55644.79 | 55644.848, feasible | **55644.793** (bound 55638.420, 300 s cap) | 55644.793 (bound 55644.793, 300 s cap) | 55434.648 (91 s) |

Every MINLP row of the #148 run but the first stopped at the 600 s cap with
the incumbent and the dual bound equal to the printed three decimals (absolute
gap < 0.01): SCIP cannot certify a literal zero gap on `sin`, so those are
optimal to that resolution rather than by status. The last row is #193's
re-run on the corrected data (2026-10-03, same PySCIPOpt 6.2.1, `--cases
ucp40-1 --time-limit 300 --pwl-segments 200`, a shared machine at a load
average near 14): the data diff reports `ucp40: IDENTICAL`, the authors'
schedule re-prices feasible, and both MINLPs find the published optimum to the
printed decimals. At the halved cap the `=` solve's bound stopped 6.4 short;
the `>=` relaxation closed, and its optimum is a lower bound on the `=` one,
so 55644.79 is certified for both. Every objective matches the authors'-data
control row.

**Tolerance.** The MINLP has no linearisation, so the only slack is SCIP's
(feasibility `1e-6`, the gap above) and Table 2's two-decimal rounding. A
match is `|Δ| < 0.01` on the objective, and that is what the authors' data
gives on all three rows (0.000, +0.001, +0.003). A ~0.1 % band, right for a
PWL comparison, could not have caught the pre-#193 `ucp40` (+59.93, +0.108 %):
a data difference can move an optimum by less than a linearisation error
does. The field diff (7.2) and the reserve infeasibility of the authors'
schedule (check 1) were the decisive evidence.

### 7.4 Formulation differences the check surfaced

None moves a proven optimum.

- **Demand is `=` in the source, `>=` by default here.** With a non-monotone
  valve-point cost, overproducing can be cheaper, so `>=` is a relaxation that
  *could* lower the optimum. On all five MINLP rows it does not (the two
  columns' incumbents agree), so the 1- and 3-period bounds are unaffected;
  longer horizons are unmeasured, and the published rows solve `=` (§2.4).
- **Startups.** `ucp_valve.py` forbids a hot start whenever `t_cold < min_off`
  or `t_cold = 0`, and every Kazarlis unit has `t_cold < min_off`. A unit must
  then stay off at least `min_off > t_cold` periods, so every startup is cold in
  the source, and in our model and verifier (§2.3). The removed PWL reference
  priced a `t_cold = 0` startup hot (30, not 60): 90 below the authors'
  `ucp13`-3p optimum and 240 below their `ucp40`-1p one.
- **The PWL reference is neither ~0.1 % nor a bound.** Over a cusp of `|sin|`
  the chord sits above the cost by up to about `d·e·Δ/2`. Summing each unit's
  worst chord error, one period of `ucp13` is exposed to 213 at 50 segments and
  47 at 200 (1.8 % and 0.4 % of 11701). Between cusps the chord can sit below
  the cost, so the reference's value is near the optimum, not a bound on it.
- **Table 2 is not conditioned on a PWL surrogate:** `ucp_valve.py` refines
  breakpoints until the lower bound of its linearised model meets an upper
  bound priced at the *true* cost, so the bounds bound the true objective.

### 7.5 Verdict

| Instance | Identity | Table 2 rows |
|---|---|---|
| `ucp13` | **Confirmed.** Field-identical, both proven optima reproduced to `< 0.01` by an exact solve. | Bounds for this instance. |
| `ucp40` | **Confirmed since #193.** #148 found `P_max` of units 19-20 at 500 against the source's 550; #193 corrected it, and the exact solve reproduces 55644.79. | Bounds for this instance. A `ucp40` result measured before #193 solved a different instance and has no gap against them. |

The same 100 MW made `ucp40` at 12 and 24 periods, and `ucp200`, infeasible
before #193 (period 12's demand plus reserve, 12628 MW, against 12622 MW of
total `P_max`); with the source's limits `ucp40` has 94 MW of slack there.
`tests/python/test_uc_chped_instances.py` pins the corrected state: 550 at
units 19-20 in every 40-unit copy, and no capacity-short period in any
committed instance.

Reproduce from the root of a checkout of `73ee2690` (the script loads the
reference solver from a path removed in #385; the instance data is
byte-identical at HEAD). Fetch the upstream files and restore the script from
git history first:

```
git show 047f2d4c:benchmarks/uc-chped/instance_identity.py > benchmarks/uc-chped/instance_identity.py
mkdir -p U/RESULTS && cd U && curl -sLO https://www.dcc.fc.up.pt/~jpp/code/valve/ucp_data.py
for c in ucp13-1 ucp13-3 ucp40-1; do curl -sL -o RESULTS/$c.txt https://www.dcc.fc.up.pt/~jpp/code/valve/RESULTS/$c.txt; done; cd ..
.venv/bin/python benchmarks/uc-chped/instance_identity.py --upstream-dir U --time-limit 600 --pwl-segments 200
.venv/bin/python benchmarks/uc-chped/instance_identity.py --upstream-dir U --data upstream --cases ucp40-1
```

`--skip-solves` runs checks 7.2 and 7.3(1) alone, in about a second. The first
command (600 s cap) reproduces the objectives of the `ours after #193` row of
§7.3; the row itself, including the `=` bound 55638.420, which depends on the
cap, needs `--time-limit 300 --cases ucp40-1`. The `ours before #193` row needs
a checkout of `79ae972^`.
