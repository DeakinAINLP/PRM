"""Render Figure 3 from the released question-level MedQA records."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from plot_style import use_style

ROOT = Path(__file__).resolve().parents[1]
FS = 9.0
INK, MUTED = "#253846", "#52616A"
BLUE, LIGHT, GRAY = "#226856", "#8DAFA0", "#D5DCDE"

def parts():
    command = [sys.executable, str(ROOT / "experiments/medqa/reproduce.py"), "--json"]
    records = json.loads(subprocess.check_output(command, text=True))["figure3"]
    rows = []
    for pair, item in records.items():
        rows.append((pair.replace("+", " + "), item["one_correct_pp"], item["both_wrong_pp"],
                     item["both_correct_pp"], item["net_gain_pp"]))
    return sorted(rows, key=lambda row: -row[-1])




def draw(output):
    use_style()
    rows = parts()
    W, H = 3.3125, 2.16
    fig = plt.figure(figsize=(W, H), facecolor="white")
    fig.text(.012, 1 - .13 / H, "Where step-level fusion gains and loses", fontsize=10, weight="bold", va="center")
    fig.text(.012, 1 - .33 / H, "Accuracy change vs. the stronger member (points)", fontsize=FS, color=MUTED, va="center")
    ax = fig.add_axes([.19, .30 / H, .64, 1.38 / H])
    hgt = .56
    for i, (name, one, wrong, right, net) in enumerate(rows):
        pos, neg = 0.0, 0.0
        if one >= 0:
            ax.barh(i, one, left=pos, height=hgt, color=BLUE, zorder=2); pos += one
        ax.barh(i, wrong, left=pos, height=hgt, color=LIGHT, zorder=2); pos += wrong
        ax.barh(i, right, left=neg, height=hgt, color=GRAY, zorder=2); neg += right
        if one < 0:
            ax.barh(i, one, left=neg, height=hgt, color=BLUE, zorder=2); neg += one
        if i == 0:
            ax.text(one / 2, i, f"{one:.1f}", ha="center", va="center_baseline", fontsize=FS, color="white", zorder=4)
            ax.text(one + wrong / 2, i, f"{wrong:.1f}", ha="center", va="center_baseline", fontsize=FS, color=INK, zorder=4)
        ax.text(neg - .10, i, f"−{abs(neg):.1f}", ha="right", va="center", fontsize=FS, color=MUTED)
        ax.text(pos + .10, i, f"+{pos:.1f}", ha="left", va="center", fontsize=FS, color=INK)
        ax.annotate(f"{net:+.1f}".replace("-", "−"), (1, i), xycoords=("axes fraction", "data"), xytext=(34, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=FS,
                    color=BLUE if net > 0 else INK, weight="bold" if i == 0 else "normal")
    ax.annotate("Net", (1, -.92), xycoords=("axes fraction", "data"), xytext=(34, 0), textcoords="offset points",
                ha="right", va="center", fontsize=FS, color=MUTED)
    ax.text(-.10, -.92, "Loses", ha="right", va="center", fontsize=FS, color=MUTED)
    ax.text(.10, -.92, "Gains", ha="left", va="center", fontsize=FS, color=MUTED)
    ax.axvline(0, linewidth=.75, color=MUTED, zorder=3)
    ax.set(xlim=(-3.3, 4.6), ylim=(len(rows) - .5, -1.35))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=FS, color=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xticks([]); ax.tick_params(axis="y", length=0, pad=6); ax.spines[:].set_visible(False)
    ly = .13 / H
    for x, col, lab in ((.012, BLUE, "one PRM correct"), (.405, LIGHT, "both wrong"), (.705, GRAY, "both correct")):
        fig.patches.append(Rectangle((x, ly - .045 / H), .030, .09 / H, transform=fig.transFigure, facecolor=col, edgecolor="none"))
        fig.text(x + .042, ly, lab, fontsize=FS, color=MUTED, va="center")
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output)
    plt.close(fig)
    for r in rows: print(r[0], *(f"{v:+.2f}" for v in r[1:]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="PDF, PNG or SVG path")
    draw(parser.parse_args().output)
