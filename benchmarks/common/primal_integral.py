"""The primal integral every benchmark scores an anytime trace with, and the
relative primal gap MINLPLib and UC-CHPED (#442) average in it.

`primal_gap` is the formula in the text of the MIPfeas blog post. MIPfeas itself
scores with its own script's penalty, `benchmarks/mipfeas/primal_integral.py`'s
`script_penalty` (#506). MINLPLib and UC-CHPED keep this one on purpose.
MINLPLib's references are best-known values, not proven optima, so a better
incumbent is a legitimate result, where the script scores that whole run 2; and the
script's floor of 1 in the denominator would make the gap absolute on its objectives
below 1. UC-CHPED's costs are far above 1 and its reference is the lowest objective
any compared run reached, so there the two agree up to the script's rounding to six
decimals, which would only lose digits.
"""

from __future__ import annotations

import math
import statistics
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

#: Below this magnitude an objective counts as zero, so that 0 vs 1e-12 does not
#: score as a 100% gap.
ZERO_TOLERANCE = 1e-6

#: Penalty for a run that never found a feasible solution.
NO_SOLUTION_GAP = 2.0

#: Penalty when incumbent and reference have opposite signs; the relative formula
#: is not meaningful across a sign change.
SIGN_FLIP_GAP = 1.0

#: Shift for the geometric mean, so that a PI of exactly 0 does not collapse it.
GEOMETRIC_MEAN_SHIFT = 0.001


def primal_gap(incumbent: float | None, reference: float) -> float:
    """|x - x*| / max(|x|, |x*|) of one incumbent against the reference value."""
    if incumbent is None:
        return NO_SOLUTION_GAP
    if abs(incumbent) < ZERO_TOLERANCE and abs(reference) < ZERO_TOLERANCE:
        return 0.0
    if incumbent * reference < 0:
        return SIGN_FLIP_GAP
    denominator = max(abs(incumbent), abs(reference))
    if denominator == 0.0:
        return 0.0
    return abs(incumbent - reference) / denominator


def primal_integral(
    trace: list[tuple[float, float]],
    reference: float,
    budget: float,
    gap: Callable[[float | None, float], float] = primal_gap,
) -> float:
    """Time-average `gap` over [0, budget].

    `trace` is the incumbent step function as (seconds, objective) pairs. Before the
    first entry the gap is NO_SOLUTION_GAP; each entry holds until the next one, and
    the last holds to the budget.
    """
    if budget <= 0:
        raise ValueError("budget must be positive")

    area = 0.0
    previous_time = 0.0
    current_gap = NO_SOLUTION_GAP
    # Sorted by time, then objective descending: CP-SAT logs to 0.01s and routinely
    # reports several improvements inside one tick. Plain tuple ordering would apply
    # the *worst* of a tied group last and hold it until the next distinct time — a
    # small, one-directional penalty against whichever engine has the denser trace,
    # which is systematically CP-SAT.
    for raw_time, objective in sorted(trace, key=lambda entry: (entry[0], -entry[1])):
        time = min(max(raw_time, 0.0), budget)
        if time > previous_time:
            area += current_gap * (time - previous_time)
            previous_time = time
        current_gap = gap(objective, reference)
    area += current_gap * (budget - previous_time)
    return area / budget


def shifted_geometric_mean(values: list[float], shift: float = GEOMETRIC_MEAN_SHIFT) -> float:
    if not values:
        return math.nan
    return math.exp(statistics.fmean(math.log(v + shift) for v in values)) - shift
