"""Draw Figure 2 from the released 36-pair audit and the two design controls."""
import argparse
import runpy
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Rectangle
from plot_style import INK, MUTED, use_style

ROOT = Path(__file__).resolve().parents[1]
GRID, DARK = "#D8DFE1", "#000000"
FUSE, FUSE_L, PROG, PROG_L = "#226856", "#8DAFA0", "#9A5F32", "#C89D7B"
RAMP = ["#F4F6F7", "#C2CDD1", "#7E8E98", "#3B4E5B"]
NAMES = {"Cf":"Confidence", "Lk":"Likelihood", "Im":"Implicit", "Ro":"Rollout", "Tr":"Tree",
         "Co":"Correctness", "Pr":"Progress", "Ge":"Generative", "Mp":"MedPRM"}
ORDER = list(NAMES)
TRIO = {"Ro", "Pr", "Mp"}
FS = 9.0
W, H = 7.0, 2.72
MW, MH = 9 * .255, 9 * .212
Y0, XA = .25, 1.12

def FA(value):
    return f"{value:.2f}".replace("-0.", "−.").replace("0.", ".")

def lum(c):
    rgb = to_rgb(c)
    lin = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb]
    return sum(a * b for a, b in zip(lin, (.2126, .7152, .0722)))

def atlas(fig, rect, values, fmt, ylabels):
    ax = fig.add_axes(rect)
    cmap = LinearSegmentedColormap.from_list("m", RAMP)
    norm = Normalize(min(values.values()), max(values.values()))
    for r, name in enumerate(ORDER):
        for c, other in enumerate(ORDER[:r]):
            v = values[frozenset((name, other))]
            fill = cmap(norm(v))
            ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, facecolor=fill, linewidth=.7, edgecolor="white"))
            s = lum(fill)
            white = 1.05 / (s + .05) > (s + .05) / (lum(DARK) + .05)
            if name in TRIO and other in TRIO:
                ax.add_patch(Rectangle((c - .445, r - .42), .89, .84, fill=False,
                                       edgecolor="white" if white else INK, linewidth=.9))
            ax.text(c, r, fmt(v), ha="center", va="center", fontsize=FS, color="white" if white else DARK)
        ax.text(r, r, "—", ha="center", va="center", color=MUTED, fontsize=FS)
    ax.set(xlim=(-.5, 8.5), ylim=(8.5, -.5))
    ax.set_xticks(range(9)); ax.set_xticklabels(ORDER, fontsize=FS)
    ax.set_yticks(range(9)); ax.set_yticklabels(ylabels, fontsize=FS)
    ax.tick_params(length=0, pad=3, colors=INK)
    ax.spines[:].set_visible(False)
    return ax

def bars_axis(fig, rect, ylim, ticks, labels):
    ax = fig.add_axes(rect)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=FS)
    ax.tick_params(axis="y", length=0, pad=3, colors=MUTED)
    ax.tick_params(axis="x", length=0, pad=5, colors=INK)
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_color(MUTED); ax.spines["bottom"].set_linewidth(.6)
    ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, linewidth=.5)
    return ax

def draw(output):
    controls = runpy.run_path(str(ROOT / 'experiments/design_controls/reproduce.py'))
    aliases = {name: short for short, name in NAMES.items()}
    native = runpy.run_path(str(ROOT / 'experiments/design_controls/native_scores.py'))
    pairs = native['verify_native']()
    correlations = {frozenset((aliases[r['prm1']], aliases[r['prm2']])): float(r['mean_spearman'])
                    for r in pairs}
    same, mixed = controls['paired_designs']()
    agreement, _ = controls['teacher_scope']()
    use_style()
    fig = plt.figure(figsize=(W, H), facecolor="white")
    top = Y0 + MH
    a = atlas(fig, [XA / W, Y0 / H, MW / W, MH / H], correlations, FA, [f"{NAMES[n]} ({n})" for n in ORDER])
    fig.text(.06 / W, (top + .40) / H, "(a)  Agreement among nine PRMs", fontsize=10, weight="bold", color=INK, va="center")
    fig.text(.06 / W, (top + .20) / H, "Within-question rank correlation (Spearman ρ)", fontsize=FS, color=MUTED, va="center")
    trio = [v for k, v in correlations.items() if k <= TRIO]
    a.text(8.45, .05, "Rollout, Progress, MedPRM", ha="right", va="center", fontsize=FS, color=INK, weight="bold")
    a.text(8.45, .95, f"mean of the boxed pairs: {mean(trio):.2f}".replace("0.", "."), ha="right", va="center", fontsize=FS, color=MUTED)

    X = 3.66
    fig.text(X / W, (top + .40) / H, "(b)  Two design comparisons", fontsize=10, weight="bold", color=INK, va="center")
    y_ax, h_ax = 0.60, 1.12
    head, unit = y_ax + h_ax + .47, y_ax + h_ax + .17
    # ---------- chart 1 ----------
    x1, w1 = X + .30, 0.95
    fig.text(X / W, head / H, "Different designs\nfuse better", fontsize=FS, weight="bold", color=INK, va="center", linespacing=1.2)
    fig.text(X / W, unit / H, "Fused accuracy (%)", fontsize=FS, color=MUTED, va="center")
    a1 = bars_axis(fig, [x1 / W, y_ax / H, w1 / W, h_ax / H], (69.6, 73.2), [70, 71, 72, 73], ["70", "71", "72", "73"])
    same, diff = 100 * same, 100 * mixed
    a1.bar([0, 1], [same - 69.6, diff - 69.6], bottom=69.6, width=.60, color=[FUSE_L, FUSE], zorder=2)
    a1.text(0, same + .08, f"{same:.1f}", ha="center", va="bottom", fontsize=FS, color=INK)
    a1.text(1, diff + .08, f"{diff:.1f}", ha="center", va="bottom", fontsize=FS, color=INK, weight="bold")
    a1.set_xlim(-.55, 1.55)
    a1.set_xticks([0, 1]); a1.set_xticklabels(["same\ndesign", "different\ndesigns"], fontsize=FS, linespacing=1.15)
    # ---------- chart 2 ----------
    x2, w2 = X + 1.78, 1.50
    L = x2 - .30
    fig.text(L / W, head / H, "The teacher's view\nshifts the ranking", fontsize=FS, weight="bold", color=INK, va="center", linespacing=1.2)
    fig.text(L / W, unit / H, "Student's agreement with", fontsize=FS, color=MUTED, va="center")
    a2 = bars_axis(fig, [x2 / W, y_ax / H, w2 / W, h_ax / H], (.27, .368), [.28, .31, .34], [".28", ".31", ".34"])
    bw = .30
    for g, code in enumerate(("rho_medprm", "rho_correctness")):
        p, f = (agreement[arm][code] for arm in ("prefix", "full"))
        a2.bar(g - bw / 2 - .025, p - .27, bottom=.27, width=bw, color=PROG_L, zorder=2)
        a2.bar(g + bw / 2 + .025, f - .27, bottom=.27, width=bw, color=PROG, zorder=2)
        a2.text(g - bw / 2 - .06, p + .002, f"{p:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=FS, color=INK)
        a2.text(g + bw / 2 + .06, f + .002, f"{f:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=FS, color=INK, weight="bold")
    a2.set_xlim(-.62, 1.62)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["MedPRM", "Correctness"], fontsize=FS)
    # legend for chart 2
    ov = fig.add_axes([0, 0, 1, 1]); ov.set_axis_off(); ov.set(xlim=(0, W), ylim=(0, H))
    ly = 0.13
    ov.text(L - .12, ly, "Teacher reads", fontsize=FS, color=MUTED, va="center")
    for xx, col, lab in ((L + .78, PROG_L, "prefix"), (L + 1.34, PROG, "full")):
        ov.add_patch(Rectangle((xx, ly - .045), .10, .09, facecolor=col, edgecolor="none"))
        ov.text(xx + .14, ly, lab, fontsize=FS, color=MUTED, va="center")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="PDF, PNG or SVG path")
    draw(parser.parse_args().output)
