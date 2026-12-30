"""The figure at the top of the README, in a light and a dark version.

Run:  python docs/figure.py        (needs matplotlib; about a minute on a CPU)

Left panel: the probability a one-logit loss asks for at an input whose label is certainly absent, against
`pos_weight`.  The lines are closed forms; the dots are measured here with `lossaudit.check_binary`, and the script
stops if a dot is off its line.  Right panel: the share of test inputs predicted "present" in the study under
`studies/multilabel_real_data/`, read from its saved run files.  Every plotted number is also written to
`docs/figure.txt`.  No number is typed by hand.

The committed files are set in the Inter typeface; where it is not installed, matplotlib falls back to DejaVu Sans
and the lettering differs slightly.
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.patches import PathPatch
from matplotlib.path import Path

import lossaudit
from lossaudit import fixes

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "..", "studies", "multilabel_real_data")
EPS = 0.1
RATIOS = (1, 2, 5, 10, 20, 50, 100)
SERIES = ("alone", "smoothed", "fix")
NAMES = {"alone": "pos_weight alone", "smoothed": "with label smoothing 0.1", "fix": "with the fix"}
ARMS = {"alone": "A", "smoothed": "B", "fix": "C"}  # the arms of the study that train with these three losses
DATA = {"goemotions": "GoEmotions", "chest": "ChestMNIST"}

# Colours: three categorical hues that stay apart under the common colour-vision deficiencies, one step each for
# a light and a dark page.  Text is never set in a series colour.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "alone": "#257de0",
        "smoothed": "#f47230",
        "fix": "#00b894",
    },
    "dark": {
        "surface": "#0d1117",
        "ink": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "alone": "#338ced",
        "smoothed": "#e76624",
        "fix": "#00a888",
    },
}


# ----------------------------------------------------------------------------------------------------------------
# The numbers
# ----------------------------------------------------------------------------------------------------------------
def closed_form(series: str, r: float) -> float:
    """Probability asked for where the label is certainly absent: r t / (r t + 1 - t) for the smoothed target t."""
    t = {"alone": 0.0, "smoothed": EPS / 2, "fix": EPS / (1 + r)}[series]
    return r * t / (r * t + 1 - t)


def measured(series: str, r: float) -> float:
    w = torch.tensor(float(r), dtype=torch.float64)
    bce = F.binary_cross_entropy_with_logits
    loss = {
        "alone": lambda z, y: bce(z, y, pos_weight=w, reduction="none"),
        "smoothed": lambda z, y: bce(z, (1 - EPS) * y + EPS / 2, pos_weight=w, reduction="none"),
        "fix": lambda z, y: fixes.binary_cross_entropy_with_logits(
            z, y, pos_weight=w, label_smoothing=EPS, reduction="none"
        ),
    }[series]
    return lossaudit.check_binary(loss, pos_weight=r).asked_when_absent


def study_shares() -> dict:
    """Share of test inputs predicted present on the labels with pos_weight of at least 30, as the study reports it:
    the mean over those labels, then over the seeds."""
    seeds = json.load(open(os.path.join(STUDY, "prereg.json")))["seeds"]
    runs = {}
    for path in sorted(glob.glob(os.path.join(STUDY, "runs", "*_test.json"))):
        run = json.load(open(path))
        runs[(run["data"], run["arm"], run["seed"])] = run
    out = {}
    for data in DATA:
        rare = [row for row in runs[(data, "A", seeds[data][0])]["labels"] if row["group"] == "H"]
        assert min(row["pos_weight"] for row in rare) >= 30
        names = [row["label"] for row in rare]
        shares = {}
        for series, arm in ARMS.items():
            per_seed = []
            for seed in seeds[data]:
                rows = {row["label"]: row for row in runs[(data, arm, seed)]["labels"]}
                per_seed.append(sum(rows[k]["pred_pos"] / rows[k]["n"] for k in names) / len(names))
            shares[series] = sum(per_seed) / len(per_seed)
        out[data] = {"labels": len(names), "seeds": len(seeds[data]), "shares": shares}
    return out


# ----------------------------------------------------------------------------------------------------------------
# The drawing.  Lengths are in points; the figure is 720 by 286 points.
# ----------------------------------------------------------------------------------------------------------------
W, H = 720.0, 286.0


def rounded_bar(ax, x0, y, length, thick, colour, radius=3.5):
    """A horizontal bar that is square at the baseline and rounded at its data end."""
    r = min(radius, length, thick / 2)
    x1, lo, hi = x0 + length, y - thick / 2, y + thick / 2
    verts = [(x0, lo), (x1 - r, lo), (x1, lo), (x1, lo + r), (x1, hi - r), (x1, hi), (x1 - r, hi), (x0, hi), (x0, lo)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO]
    ax.add_patch(PathPatch(Path(verts, codes + [Path.CLOSEPOLY]), facecolor=colour, edgecolor="none"))


def draw(theme: dict, points: dict, shares: dict, path: str) -> None:
    fig = plt.figure(figsize=(W / 72, H / 72))
    canvas = fig.add_axes((0, 0, 1, 1))
    canvas.set_xlim(0, W)
    canvas.set_ylim(0, H)
    canvas.axis("off")
    ink, muted = theme["ink"], theme["muted"]

    # ---- left panel: what the loss asks for
    canvas.text(6, H - 17, "What the loss asks for", color=ink, fontsize=11.5, fontweight="semibold")
    canvas.text(
        6, H - 33, "Probability asked for at an input whose label is certainly absent", color=muted, fontsize=9.3
    )
    canvas.text(
        6, H - 46, "Lines: closed form.  Dots: measured with lossaudit.check_binary.", color=muted, fontsize=9.3
    )
    left, bottom, width, height = 36.0, 44.0, 262.0, 178.0
    ax = fig.add_axes((left / W, bottom / H, width / W, height / H))
    ax.set_xscale("log")
    ax.set_xlim(0.88, 114)
    ax.set_ylim(-0.045, 1.03)
    ax.set_facecolor("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis"])
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_xticks(RATIOS, [str(r) for r in RATIOS])
    ax.set_xticks([], minor=True)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.tick_params(length=0, labelsize=9, labelcolor=muted, pad=5)
    for level in (0, 0.25, 0.75, 1):
        ax.axhline(level, color=theme["grid"], linewidth=0.8, zorder=1)
    ax.axhline(0.5, color=muted, linewidth=1.3, dashes=(4.5, 3), zorder=2)
    ax.text(0.93, 0.53, "decision threshold 0.5", color=muted, fontsize=9, va="bottom")
    ax.set_xlabel("pos_weight", color=muted, fontsize=9.3, labelpad=5)

    dense = torch.logspace(0, 2, 240, dtype=torch.float64).tolist()
    for series in SERIES:
        colour = theme[series]
        ax.plot(dense, [closed_form(series, r) for r in dense], color=colour, linewidth=1.9, zorder=3)
        ax.plot(
            RATIOS,
            [points[series][r]["measured"] for r in RATIOS],
            linestyle="none",
            marker="o",
            markersize=7.6,
            markerfacecolor=colour,
            markeredgecolor=theme["surface"],
            markeredgewidth=1.6,
            zorder=4,
            clip_on=False,
        )
        ax.annotate(
            NAMES[series],
            xy=(RATIOS[-1], closed_form(series, RATIOS[-1])),
            xytext=(10, 0),
            textcoords="offset points",
            color=ink,
            fontsize=9.5,
            va="center",
            annotation_clip=False,
        )
    ax.annotate(
        "crosses at pos_weight = 19",
        xy=(19, 0.5),
        xytext=(9, -15),
        textcoords="offset points",
        color=muted,
        fontsize=9,
        va="center",
    )

    # ---- right panel: what trained networks do
    x_panel = 446.0
    canvas.text(x_panel, H - 17, "What trained networks do", color=ink, fontsize=11.5, fontweight="semibold")
    canvas.text(x_panel, H - 33, "Share of test inputs predicted “present”, rare labels", color=muted, fontsize=9.3)
    canvas.text(x_panel, H - 46, "(pos_weight of at least 30; mean over labels and seeds)", color=muted, fontsize=9.3)
    x_base, full, row, thick = x_panel + 122.0, 106.0, 21.0, 13.0
    y = H - 74.0
    for data, title in DATA.items():
        info = shares[data]
        canvas.text(x_panel, y, f"{title}, {info['labels']} rare labels", color=ink, fontsize=9.5, fontweight="medium")
        top = y - 9
        for series in SERIES:
            y -= row
            share = info["shares"][series]
            canvas.text(x_base - 8, y, NAMES[series], color=ink, fontsize=9.5, ha="right", va="center_baseline")
            rounded_bar(canvas, x_base, y, share * full, thick, theme[series])
            canvas.text(
                x_base + share * full + 6, y, f"{100 * share:.1f}%", color=ink, fontsize=9.5, va="center_baseline"
            )
        canvas.plot([x_base, x_base], [y - thick / 2 - 3, top], color=theme["axis"], linewidth=0.8)
        y -= row + 13

    fig.savefig(path, format="svg", transparent=True, metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]  # Inter where it is installed
    plt.rcParams["svg.hashsalt"] = "lossaudit"

    points = {s: {r: {"closed": closed_form(s, r), "measured": measured(s, r)} for r in RATIOS} for s in SERIES}
    for series in SERIES:
        for r in RATIOS:
            assert abs(points[series][r]["measured"] - points[series][r]["closed"]) < 1e-3, (series, r)
    shares = study_shares()

    lines = [
        "Numbers of docs/figure-light.svg and docs/figure-dark.svg, written by docs/figure.py.",
        "",
        f"Left panel: probability asked for where the label is certainly absent (smoothing {EPS}).",
        f"{'pos_weight':>10}  " + "  ".join(f"{NAMES[s] + ': closed form, measured':>44}" for s in SERIES),
    ]
    for r in RATIOS:
        cells = [f"{points[s][r]['closed']:>35.4f}, {points[s][r]['measured']:.4f}" for s in SERIES]
        lines.append(f"{r:>10}  " + "  ".join(f"{c:>44}" for c in cells))
    lines += ["", "Right panel: share of test inputs predicted present, labels with pos_weight of at least 30."]
    for data, title in DATA.items():
        info = shares[data]
        cells = ", ".join(f"{NAMES[s]} {100 * info['shares'][s]:.1f}%" for s in SERIES)
        lines.append(f"  {title} ({info['labels']} labels, {info['seeds']} seeds): {cells}")
    with open(os.path.join(HERE, "figure.txt"), "w") as out:
        out.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    for mode, theme in THEMES.items():
        draw(theme, points, shares, os.path.join(HERE, f"figure-{mode}.svg"))


if __name__ == "__main__":
    main()
