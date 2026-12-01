"""Draw the docs site's method figure and favicon (#478).

Run it from the repository root; it needs no build and no solve:

    .venv/bin/python docs/figures/make_method.py

It writes, next to itself, `method-light.svg` and `method-dark.svg` (the README's
and the landing page's figure, one per colour mode: README's first model as an
expression DAG, and the search loop of dev/architecture.md's Main Loop), and
`favicon.svg` (a DAG of four nodes). The loop shows the default path and marks
what a solve runs only when asked; update it when that path changes.
"""

from dataclasses import dataclass
from pathlib import Path

from make_schedule import DARK, LIGHT, Palette, svg

HERE = Path(__file__).resolve().parent

WIDTH = 760.0
HEIGHT = 440.0
FONT = "font-family='system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"
TITLE = "cbls: a model as an expression DAG, and the search loop over it"

# A browser tab may be light or dark: an amber between the two modes'.
FAVICON_ACCENT = "#d97706"

Point = tuple[float, float]


@dataclass(frozen=True)
class Node:
    """A DAG node; `cone` marks the ones a move of y re-evaluates."""

    label: str
    x: float
    y: float
    half_width: float
    cone: bool
    row: bool = False


# README's first model: min x*x + s*sin(y) s.t. s >= 3, with s = x + y.
# Variables at the bottom, the constraint and the objective's soft row on top.
NODES = {
    "x": Node("x", 70, 365, 24, False),
    "y": Node("y", 210, 365, 24, True),
    "xx": Node("x · x", 55, 270, 30, False),
    "sin": Node("sin(y)", 180, 270, 34, True),
    "s": Node("s = x + y", 300, 270, 44, True),
    "prod": Node("s · sin(y)", 215, 190, 44, True),
    "obj": Node("obj = x·x + s·sin(y)", 110, 125, 86, True),
    "bound": Node("obj ≤ bound", 110, 60, 54, True, True),
    "geq": Node("s ≥ 3", 310, 60, 36, True, True),
}
EDGES = (
    ("x", "xx"),
    ("x", "s"),
    ("y", "sin"),
    ("y", "s"),
    ("sin", "prod"),
    ("s", "prod"),
    ("xx", "obj"),
    ("prod", "obj"),
    ("obj", "bound"),
    ("s", "geq"),
)
NODE_HALF_HEIGHT = 14.0

# The loop's steps: a title and a note. The polish, dashed, is off unless asked for;
# the kick's note says the same of its LNS. A note stays under ~250 px at 11.5 px
# Helvetica, so it fits the 290 px box in WebKit's wider system-ui font too.
STEPS = (
    ("Pick a batch", "Feasibility Jump, Novelty, or Structural (List/Set)"),
    ("Run it under GLS weights", "violated rows gain weight at a local minimum"),
    ("Really feasible? Record the best", "tighten the soft row obj ≤ bound"),
    ("Polish the continuous variables", "inner solver, with intensify=True"),
    ("No progress for long? Kick", "perturb; LNS if on; pool state if multi-threaded"),
)
LOOP_LEFT = 430.0
LOOP_RIGHT = 720.0
STEP_HEIGHT = 52.0
STEP_GAP = 22.0
LOOP_TOP = 48.0


def text(x: float, y: float, s: str, size: float, color: str, anchor: str, weight: int) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}" {FONT}>{s}</text>'
    )


def arrow(points: list[Point], color: str) -> str:
    """A polyline ending in a filled head, in the direction of its last segment."""
    (x0, y0), (x1, y1) = points[-2], points[-1]
    length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    head = [(x1, y1), (x1 - 8 * ux + 4 * uy, y1 - 8 * uy - 4 * ux)]
    head.append((x1 - 8 * ux - 4 * uy, y1 - 8 * uy + 4 * ux))
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    tip = " ".join(f"{x:.1f},{y:.1f}" for x, y in head)
    return (
        f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="1.5"/>'
        f'<polygon points="{tip}" fill="{color}"/>'
    )


def dag_panel(pal: Palette, muted: str) -> list[str]:
    body = [text(16, 24, "The model: an expression DAG", 14, pal.ink, "start", 600)]
    for src, dst in EDGES:
        a, b = NODES[src], NODES[dst]
        # The cone's edges: both ends re-evaluated, from y up.
        hot = a.cone and b.cone
        body.append(
            arrow(
                [(a.x, a.y - NODE_HALF_HEIGHT), (b.x, b.y + NODE_HALF_HEIGHT)],
                pal.accent if hot else muted,
            )
        )
    for node in NODES.values():
        color = pal.accent if node.cone else muted
        radius = 3 if node.row else NODE_HALF_HEIGHT
        body.append(
            f'<rect x="{node.x - node.half_width:.1f}" y="{node.y - NODE_HALF_HEIGHT:.1f}" '
            f'width="{2 * node.half_width:.1f}" height="{2 * NODE_HALF_HEIGHT:.1f}" '
            f'rx="{radius}" fill="{pal.background}" stroke="{color}" stroke-width="1.8"/>'
        )
        body.append(text(node.x, node.y + 4.5, node.label, 13, pal.ink, "middle", 500))
    body.append(
        text(
            16,
            412,
            "Moving y re-evaluates its cone (amber), never x · x.",
            12.5,
            muted,
            "start",
            400,
        )
    )
    body.append(
        text(16, 430, "Square: the rows. The objective's is soft.", 12.5, muted, "start", 400)
    )
    return body


def loop_panel(pal: Palette, muted: str) -> list[str]:
    body = [text(LOOP_LEFT, 24, "The search: a loop of batches", 14, pal.ink, "start", 600)]
    middle = (LOOP_LEFT + LOOP_RIGHT) / 2
    tops = [LOOP_TOP + i * (STEP_HEIGHT + STEP_GAP) for i in range(len(STEPS))]
    for i, ((title, note), top) in enumerate(zip(STEPS, tops, strict=True)):
        optional = i == 3
        dash = ' stroke-dasharray="5 3"' if optional else ""
        body.append(
            f'<rect x="{LOOP_LEFT:.1f}" y="{top:.1f}" width="{LOOP_RIGHT - LOOP_LEFT:.1f}" '
            f'height="{STEP_HEIGHT:.1f}" rx="6" fill="{pal.background}" '
            f'stroke="{muted if optional else pal.accent}" stroke-width="1.8"{dash}/>'
        )
        body.append(text(middle, top + 22, title, 13.5, pal.ink, "middle", 600))
        body.append(text(middle, top + 40, note, 11.5, muted, "middle", 400))
        if i + 1 < len(STEPS):
            body.append(arrow([(middle, top + STEP_HEIGHT), (middle, tops[i + 1])], muted))
    # Infeasible: past the record and the polish, to the stagnation check.
    side = LOOP_LEFT - 16
    y_run, y_kick = tops[1] + STEP_HEIGHT / 2, tops[4] + STEP_HEIGHT / 2
    body.append(
        arrow([(LOOP_LEFT, y_run), (side, y_run), (side, y_kick), (LOOP_LEFT, y_kick)], muted)
    )
    body.append(
        f'<g transform="translate({side - 6:.1f},{(y_run + y_kick) / 2:.1f}) rotate(-90)">'
        + text(0, 0, "not feasible", 11.5, muted, "middle", 400)
        + "</g>"
    )
    # Repeat: back to the first step.
    back = LOOP_RIGHT + 16
    y_first = tops[0] + STEP_HEIGHT / 2
    body.append(
        arrow(
            [(LOOP_RIGHT, y_kick), (back, y_kick), (back, y_first), (LOOP_RIGHT, y_first)],
            pal.accent,
        )
    )
    body.append(text(LOOP_LEFT, 430, "Dashed: only when asked for.", 12.5, muted, "start", 400))
    return body


def draw_favicon(color: str) -> str:
    """A diamond DAG: one variable, two nodes that share it, one root.

    Strokes of 2.5 px and nodes of 5 px at 16 px keep the tab icon legible.
    """
    top, left, right, bottom = (32.0, 11.0), (11.0, 32.0), (53.0, 32.0), (32.0, 53.0)
    body = [
        f'<line x1="{a[0]:g}" y1="{a[1]:g}" x2="{b[0]:g}" y2="{b[1]:g}" stroke="{color}" '
        'stroke-width="10" stroke-linecap="round"/>'
        for a, b in ((bottom, left), (bottom, right), (left, top), (right, top))
    ]
    body += [
        f'<circle cx="{x:g}" cy="{y:g}" r="10.5" fill="{color}"/>'
        for x, y in (top, left, right, bottom)
    ]
    return svg(64, 64, "cbls", body)


def main() -> None:
    for mode, pal, muted in (("light", LIGHT, "#6b7280"), ("dark", DARK, "#9ca3af")):
        body = dag_panel(pal, muted) + loop_panel(pal, muted)
        (HERE / f"method-{mode}.svg").write_text(svg(WIDTH, HEIGHT, TITLE, body))
    (HERE / "favicon.svg").write_text(draw_favicon(FAVICON_ACCENT))


if __name__ == "__main__":
    main()
