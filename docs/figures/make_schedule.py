"""Draw the docs site's problem figure, logo and favicon from a real cbls solve.

Run it from the repository root after the gate's build fence, which builds the
`cbls_uc_chped` runner:

    .venv/bin/python docs/figures/make_schedule.py

It solves INSTANCE over PERIODS hours with the runner, the model of
benchmarks/uc-chped/uc_model.h with the source's equality demand, has
benchmarks/uc-chped/check_solutions.py check the solution against Pedroso et
al.'s model, and writes, next to itself, `schedule-light.svg` and
`schedule-dark.svg` (the landing page's figure, one per Furo colour mode: each
unit's hourly dispatch stacked, and the committed capacity), `logo-light.svg`
and `logo-dark.svg` (the sidebar logo: the valve-point term of the instance's
largest unit, the term CP-SAT cannot state), `favicon.svg` (fewer of its
arches, heavier), and `schedule-card.png` (the light figure on a white card:
conf.py's Open Graph image). The docs build uses the committed files and never
runs this script.
"""

import json
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNNER = ROOT / "build" / "cbls_uc_chped"
INSTANCES = ROOT / "benchmarks" / "instances" / "uc-chped"
CHECKER = ROOT / "benchmarks" / "uc-chped" / "check_solutions.py"

# Pedroso et al.'s 13-unit instance over its full day.
INSTANCE = "ucp13"
PERIODS = 24
# One thread and an iteration cap, not a time limit, so that the schedule is
# the same on every run of one build and platform.
ITERATIONS = 2_000_000
SEED = 1

FIGURE_WIDTH = 640.0
FIGURE_HEIGHT = 300.0
MARGIN = 16.0
# Alternate bands are drawn at these opacities of the accent, so that two
# neighbouring units stay apart without a second hue.
BAND_OPACITY = (0.95, 0.6)
# The link-preview card: LinkedIn's 1.91:1 image, drawn SUPERSAMPLE times
# larger and scaled down, so that its edges are smooth.
CARD_SIZE = (1200, 627)
CARD_MARGIN = 48.0
CARD_BACKGROUND = "#ffffff"
SUPERSAMPLE = 4


@dataclass(frozen=True)
class Palette:
    """Colours of one Furo mode; `accent` is conf.py's color-brand-primary."""

    accent: str
    ink: str
    background: str


def conf_colour(name: str) -> str:
    """An accent colour as docs/conf.py sets it, so the two cannot drift."""
    found = re.search(
        rf'^{name} = "(#[0-9a-fA-F]{{6}})"$', (HERE.parent / "conf.py").read_text(), re.M
    )
    if not found:
        raise SystemExit(f"docs/conf.py sets no {name}")
    return found[1]


LIGHT = Palette(accent=conf_colour("ACCENT_LIGHT"), ink="#111827", background="#ffffff")
DARK = Palette(accent=conf_colour("ACCENT_DARK"), ink="#f3f4f6", background="#131416")
# A browser tab may be light or dark: an amber between the two modes'.
FAVICON_ACCENT = "#d97706"

Point = tuple[float, float]


@dataclass(frozen=True)
class Schedule:
    """A checked solution: `p[u][t]` is unit u's dispatch in hour t."""

    p: list[list[float]]
    committed: list[float]
    cost: float


@dataclass(frozen=True)
class Frame:
    """Maps (hour, MW) onto a canvas, hours 0..periods left to right, MW up."""

    periods: int
    top_mw: float
    left: float
    top: float
    width: float
    height: float

    def __call__(self, hour: float, mw: float) -> Point:
        return (
            self.left + hour / self.periods * self.width,
            self.top + (1.0 - mw / self.top_mw) * self.height,
        )


def solve(inst: dict[str, Any]) -> Schedule:
    """Run the runner on INSTANCE, check its solution, return the schedule."""
    if not RUNNER.is_file():
        raise SystemExit(f"{RUNNER} not built: run the build fence first")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        subprocess.run(
            [
                str(RUNNER),
                str(INSTANCES),
                "--instance",
                INSTANCE,
                "--periods",
                str(PERIODS),
                "--threads",
                "1",
                "--no-time-limit",
                "--max-iterations",
                str(ITERATIONS),
                "--seed",
                str(SEED),
                "--demand-equality",
                "--verify",
                "--out",
                str(out / "row.csv"),
                "--solution-out",
                str(out / "solution.jsonl"),
            ],
            # stderr passes through, so a refusal says why.
            check=True,
            stdout=subprocess.DEVNULL,
        )
        # The engine-independent check of check_solutions.py, against `=` demand.
        subprocess.run(
            [sys.executable, str(CHECKER), str(INSTANCES), str(out / "solution.jsonl")],
            check=True,
        )
        lines = (out / "solution.jsonl").read_text().splitlines()
    if len(lines) != 1:
        raise SystemExit(f"expected one solution, got {len(lines)}")
    sol = json.loads(lines[0])
    y: list[list[int]] = sol["y"]
    committed = [
        math.fsum(inst["P_max"][u] * y[u][t] for u in range(len(y))) for t in range(PERIODS)
    ]
    return Schedule(p=sol["p"], committed=committed, cost=float(sol["objective"]))


def bands(sched: Schedule) -> list[list[Point]]:
    """Each unit's band as (hour, MW) corners, stacked on the units before it.

    An hour is a step: the dispatch is constant within it.
    """
    below = [0.0] * PERIODS
    out: list[list[Point]] = []
    for row in sched.p:
        above = [b + q for b, q in zip(below, row, strict=True)]
        upper: list[Point] = [
            pt for t in range(PERIODS) for pt in ((t, above[t]), (t + 1, above[t]))
        ]
        lower: list[Point] = [
            pt for t in reversed(range(PERIODS)) for pt in ((t + 1, below[t]), (t, below[t]))
        ]
        out.append(upper + lower)
        below = above
    return out


def capacity_steps(sched: Schedule) -> list[Point]:
    """The committed capacity as a step line over the hours."""
    return [
        pt for t in range(PERIODS) for pt in ((t, sched.committed[t]), (t + 1, sched.committed[t]))
    ]


def figure_frame(sched: Schedule, width: float, height: float, margin: float) -> Frame:
    return Frame(
        periods=PERIODS,
        top_mw=max(sched.committed),
        left=margin,
        top=margin,
        width=width - 2 * margin,
        height=height - 2 * margin,
    )


def svg(width: float, height: float, title: str, body: list[str]) -> str:
    """A standalone SVG document with a transparent background."""
    w, h = f"{width:.0f}", f"{height:.0f}"
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img">',
            f"<title>{title}</title>",
            *body,
            "</svg>",
            "",
        ]
    )


def points_attr(frame: Frame, pts: list[Point]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in (frame(h, mw) for h, mw in pts))


def draw_figure(sched: Schedule, pal: Palette) -> str:
    """The stacked dispatch, the demand its top edge, under the committed capacity."""
    frame = figure_frame(sched, FIGURE_WIDTH, FIGURE_HEIGHT, MARGIN)
    body = []
    for u, band in enumerate(bands(sched)):
        if all(q == 0.0 for q in sched.p[u]):
            continue
        body.append(
            f'<polygon points="{points_attr(frame, band)}" fill="{pal.accent}" '
            f'fill-opacity="{BAND_OPACITY[u % 2]}" stroke="{pal.background}" '
            'stroke-width="0.6" stroke-linejoin="round"/>'
        )
    body.append(
        f'<polyline points="{points_attr(frame, capacity_steps(sched))}" fill="none" '
        f'stroke="{pal.ink}" stroke-width="1.5" stroke-dasharray="5 4"/>'
    )
    x0, y0 = frame(0, 0)
    x1, _ = frame(PERIODS, 0)
    body.append(
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y0:.1f}" '
        f'stroke="{pal.ink}" stroke-width="1.5"/>'
    )
    return svg(FIGURE_WIDTH, FIGURE_HEIGHT, f"cbls's unit commitment for {INSTANCE}", body)


def draw_card(sched: Schedule, pal: Palette) -> Image.Image:
    """The figure as a CARD_SIZE PNG on CARD_BACKGROUND, for link previews."""
    width, height = (side * SUPERSAMPLE for side in CARD_SIZE)
    margin = CARD_MARGIN * SUPERSAMPLE
    frame = figure_frame(sched, width, height, margin)
    unit = (height - 2 * margin) / (FIGURE_HEIGHT - 2 * MARGIN)
    image = Image.new("RGB", (width, height), CARD_BACKGROUND)
    draw = ImageDraw.Draw(image, "RGBA")
    accent = ImageColor.getrgb(pal.accent)
    for u, band in enumerate(bands(sched)):
        if all(q == 0.0 for q in sched.p[u]):
            continue
        alpha = round(255 * BAND_OPACITY[u % 2])
        draw.polygon(
            [frame(h, mw) for h, mw in band],
            fill=(*accent[:3], alpha),
            outline=CARD_BACKGROUND,
            width=max(1, round(0.6 * unit)),
        )
    steps = [frame(h, mw) for h, mw in capacity_steps(sched)]
    dash, gap = 5 * unit, 4 * unit
    for a, b in zip(steps, steps[1:], strict=False):
        dashed_segment(draw, a, b, dash, gap, pal.ink, round(1.5 * unit))
    draw.line([frame(0, 0), frame(PERIODS, 0)], fill=pal.ink, width=round(1.5 * unit))
    return image.resize(CARD_SIZE, Image.Resampling.LANCZOS)


def dashed_segment(
    draw: ImageDraw.ImageDraw, a: Point, b: Point, dash: float, gap: float, color: str, width: int
) -> None:
    """A dashed straight line from a to b; PIL draws none of its own."""
    length = math.dist(a, b)
    s = 0.0
    while s < length:
        e = min(s + dash, length)
        draw.line(
            [
                (a[0] + (b[0] - a[0]) * s / length, a[1] + (b[1] - a[1]) * s / length),
                (a[0] + (b[0] - a[0]) * e / length, a[1] + (b[1] - a[1]) * e / length),
            ],
            fill=color,
            width=width,
        )
        s = e + gap


SAMPLES_PER_ARCH = 32
# The curve's height over its width: the sidebar logo's four arches, the
# favicon's three, each arch about as tall as it is wide or less.
LOGO_ASPECT = 0.3
ICON_ASPECT = 0.5


def valve_point(inst: dict[str, Any], unit: int, arches: int) -> list[Point]:
    """The term |d sin(e (Pmin - P))| of `unit` over its first `arches` whole
    arches, from Pmin: SAMPLES_PER_ARCH points each, so every cusp is a sample."""
    d, e, pmin = inst["d"][unit], inst["e"][unit], inst["P_min"][unit]
    span = arches * math.pi / e
    samples = arches * SAMPLES_PER_ARCH
    return [
        (pmin + span * k / samples, abs(d * math.sin(e * (-span * k / samples))))
        for k in range(samples + 1)
    ]


def draw_logo(curve: list[Point], color: str, size: float, icon: bool) -> str:
    """The valve-point term as a line: wide for the sidebar, square for a tab.

    The arches are squat, so that they read as a rectified sine rather than
    letters. An `icon` is square, the curve centred in it, with strokes heavy
    enough to read at 16 pixels.
    """
    line = size / 8 if icon else size / 40
    pad = line
    width = size
    curve_height = (width - 2 * pad) * (ICON_ASPECT if icon else LOGO_ASPECT)
    height = size if icon else curve_height + 2 * pad
    base = (height + curve_height) / 2
    xs = [p[0] for p in curve]
    top = max(p[1] for p in curve)
    scale_x = (width - 2 * pad) / (max(xs) - min(xs))
    scale_y = curve_height / top
    pts = " ".join(
        f"{pad + (x - min(xs)) * scale_x:.2f},{base - y * scale_y:.2f}" for x, y in curve
    )
    body = [
        f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{line:.2f}" '
        'stroke-linejoin="miter" stroke-linecap="round"/>'
    ]
    return svg(width, height, "cbls", body)


def largest_unit(inst: dict[str, Any]) -> int:
    return max(range(int(inst["n_units"])), key=lambda u: inst["P_max"][u])


def main() -> None:
    inst = json.loads((INSTANCES / f"{INSTANCE}.jsonl").read_text())
    sched = solve(inst)
    for mode, pal in (("light", LIGHT), ("dark", DARK)):
        (HERE / f"schedule-{mode}.svg").write_text(draw_figure(sched, pal))
    unit = largest_unit(inst)
    for mode, pal in (("light", LIGHT), ("dark", DARK)):
        (HERE / f"logo-{mode}.svg").write_text(
            draw_logo(valve_point(inst, unit, 4), pal.accent, 128.0, icon=False)
        )
    (HERE / "favicon.svg").write_text(
        draw_logo(valve_point(inst, unit, 3), FAVICON_ACCENT, 64.0, icon=True)
    )
    draw_card(sched, LIGHT).save(HERE / "schedule-card.png", optimize=True)
    known = inst["known_bounds"].get(str(PERIODS))
    vs_known = f" (Pedroso et al.'s bounds {known[0]:.0f}-{known[1]:.0f})" if known else ""
    print(f"{INSTANCE} over {PERIODS} periods: cost {sched.cost:.2f}{vs_known}")


if __name__ == "__main__":
    main()
