"""Draw the docs site's method figure, logo and favicon (#478, #488).

Run it from the repository root; it needs no build and no solve:

    .venv/bin/python docs/figures/make_method.py

It writes, next to itself, `method-light.svg` and `method-dark.svg` (the README's
and the landing page's figure, one per colour mode: README's first model as an
expression DAG, and the search loop of dev/architecture.md's Main Loop),
`logo-light.svg` and `logo-dark.svg` (the sidebar's logo: that DAG without its
labels), and `favicon.svg` (five of its nodes). The loop shows
the default path and marks what a solve runs only when asked; update it when
that path changes.
"""

from dataclasses import dataclass
from pathlib import Path

from make_schedule import DARK, LIGHT, Palette, svg

HERE = Path(__file__).resolve().parent

WIDTH = 760.0
HEIGHT = 440.0
FONT = "font-family='system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"
TITLE = "cbls: a model as an expression DAG, and the search loop over it"

# What the cone leaves out, per colour mode.
MUTED_LIGHT = "#6b7280"
MUTED_DARK = "#9ca3af"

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


@dataclass(frozen=True)
class Mark:
    """The DAG above without its labels, `nodes` of it, in a canvas of `size`.

    `levelled` spaces NODES' levels evenly and spreads each level's nodes across
    the width in their order, a node alone keeping its x, so that a small canvas
    keeps them apart.
    """

    nodes: tuple[str, ...]
    size: Point
    radius: float
    stroke: float
    levelled: bool


# The logo, at its own size in Furo's sidebar: all of NODES.
LOGO = Mark(tuple(NODES), (82.0, 96.0), 6.0, 2.6, levelled=False)
# The favicon: s · sin(y) with s = x + y, the fewest nodes that keep y shared;
# all nine merge at 16 px. Strokes of 2.5 px and nodes of 5 px at 16 px. A browser
# tab may be light or dark: an amber and a grey between the two modes'.
FAVICON = Mark(("x", "y", "sin", "s", "prod"), (64.0, 64.0), 10.0, 10.0, levelled=True)
FAVICON_ACCENT = "#d97706"
FAVICON_MUTED = "#8b919c"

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


def mark_edges(nodes: tuple[str, ...]) -> list[tuple[str, str]]:
    """EDGES between `nodes`, a path through the nodes left out as one edge."""
    out = []
    for src in nodes:
        stack, seen = [src], {src}
        while stack:
            at = stack.pop()
            for a, b in EDGES:
                if a != at or b in seen:
                    continue
                seen.add(b)
                if b in nodes:
                    out.append((src, b))
                else:
                    stack.append(b)
    return out


def mark_layout(mark: Mark) -> dict[str, Point]:
    """Each of the mark's nodes in the unit square, y down: where NODES has it,
    or, `levelled`, its level's place."""
    nodes = {n: NODES[n] for n in mark.nodes}
    xs = [v.x for v in nodes.values()]
    ys = [v.y for v in nodes.values()]

    def unit(c: float, cs: list[float]) -> float:
        return (c - min(cs)) / (max(cs) - min(cs))

    if not mark.levelled:
        return {n: (unit(v.x, xs), unit(v.y, ys)) for n, v in nodes.items()}
    levels = sorted(set(ys))
    out = {}
    for n, v in nodes.items():
        level = [k for _, k in sorted((u.x, k) for k, u in nodes.items() if u.y == v.y)]
        x = unit(v.x, xs) if len(level) == 1 else level.index(n) / (len(level) - 1)
        out[n] = (x, levels.index(v.y) / (len(levels) - 1))
    return out


def draw_mark(mark: Mark, hot: str, cold: str) -> str:
    """The mark's nodes laid out by mark_layout in its canvas: dots, the rows
    squares, the cone in `hot` and the rest in `cold`."""
    width, height = mark.size
    pad = mark.radius
    at = {
        n: (pad + x * (width - 2 * pad), pad + y * (height - 2 * pad))
        for n, (x, y) in mark_layout(mark).items()
    }
    # The cone's edges, as on dag_panel: both ends re-evaluated. Drawn last, so
    # that they cross over the others.
    edges = [(a, b, NODES[a].cone and NODES[b].cone) for a, b in mark_edges(mark.nodes)]
    body = [
        f'<line x1="{at[a][0]:.1f}" y1="{at[a][1]:.1f}" x2="{at[b][0]:.1f}" '
        f'y2="{at[b][1]:.1f}" stroke="{hot if hot_edge else cold}" '
        f'stroke-width="{mark.stroke:g}" stroke-linecap="round"/>'
        for a, b, hot_edge in sorted(edges, key=lambda e: e[2])
    ]
    r = mark.radius
    for n, (x, y) in at.items():
        fill = hot if NODES[n].cone else cold
        if NODES[n].row:
            body.append(
                f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r:g}" height="{2 * r:g}" '
                f'rx="{r / 4:g}" fill="{fill}"/>'
            )
        else:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:g}" fill="{fill}"/>')
    return svg(width, height, "cbls", body)


def main() -> None:
    for mode, pal, muted in (("light", LIGHT, MUTED_LIGHT), ("dark", DARK, MUTED_DARK)):
        body = dag_panel(pal, muted) + loop_panel(pal, muted)
        (HERE / f"method-{mode}.svg").write_text(svg(WIDTH, HEIGHT, TITLE, body))
        (HERE / f"logo-{mode}.svg").write_text(draw_mark(LOGO, pal.accent, muted))
    (HERE / "favicon.svg").write_text(draw_mark(FAVICON, FAVICON_ACCENT, FAVICON_MUTED))
    print("Now run docs/figures/make_card.py: the link cards are drawn from this figure.")


if __name__ == "__main__":
    main()
