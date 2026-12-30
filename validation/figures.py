"""Plot actual voxel arrays produced by replay.py. No spatial smoothing in these panels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import Patch

INK, MUTED, RULE = "#182d37", "#485f6a", "#cbd8db"
TEAL, RUST = "#006b6b", "#ad442a"
MARK, ADD, LOSE = ("#f8cc53", "#32d7da", "#ff7859")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": RULE,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.unicode_minus": True,
})


def jsonl(f):
    return [json.loads(s) for s in f.read_text().splitlines()]


def gray(a, support):
    lo, hi = np.percentile(support[(support > 0) & np.isfinite(support)], [1, 99])
    return np.clip((a.astype(float) - lo) / max(1, hi - lo), 0, 1)


def picture(ax, values):
    ax.imshow(values, interpolation="nearest", cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def finish(fig, file):
    fig.savefig(file, dpi=150, bbox_inches="tight", pad_inches=.15, facecolor="white",
                metadata={"Software": "r2labels", "License": "CC BY-NC 4.0"})
    plt.close(fig)


def alignment(scores, bank, out):
    diff = np.array([r["difference"] for r in scores])
    rank = np.argsort(diff)
    cases = [int(rank[0]), int(np.argmin(abs(diff - np.median(diff)))), int(rank[-1])]
    fig = plt.figure(figsize=(12.2, 8.8))
    fig.text(.015, .946, "PHerc0841    /    Where does the stored inverse help?", fontsize=20, weight="bold")
    fig.text(.015, .902, f"Gradient correlation rises in {(diff > 0).sum()} of {len(diff)} blocks. "
             f"The median paired change is {np.median(diff):+.3f}.", fontsize=13, color=MUTED)
    grid = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, .25, 1.42], left=.121, right=.985,
                            bottom=.121, top=.811, wspace=.055, hspace=.17)
    for j, (case, tag) in enumerate(zip(cases, ["Largest loss", "Near median", "Largest gain"])):
        block = bank[case]
        record = scores[case]
        for k, label in enumerate(["Fixed CT", "Affine inverse", "Stored inverse"]):
            ax = fig.add_subplot(grid[j, k])
            picture(ax, gray(block[k, 8], block[0] if k == 0 else block[1:]))
            if j == 0:
                ax.set_title(label, fontsize=12, weight="bold", pad=10)
            if k == 0:
                ax.text(-.09, .64, tag, ha="right", transform=ax.transAxes, fontsize=11, weight="bold")
                ax.text(-.09, .50, f"Case {case:02}", ha="right", transform=ax.transAxes,
                        color=MUTED, fontsize=10)
                ax.text(-.09, .36, f"{diff[case]:+.3f}", ha="right", transform=ax.transAxes,
                        color=TEAL if diff[case] > 0 else RUST, fontsize=12, weight="bold")
            else:
                ax.text(.94, .06, f"{record['affine' if k == 1 else 'stored']:.3f}",
                        transform=ax.transAxes, color="white", ha="right", fontsize=11,
                        bbox=dict(facecolor="#0e1b21", edgecolor="none", alpha=.86, pad=2.4))
    ax = fig.add_subplot(grid[:, 4])
    ax.set_title("All 48 paired changes", fontsize=12, pad=10, weight="bold")
    ax.axvline(0, color=INK, linewidth=1, zorder=0)
    for j, i in enumerate(rank):
        c = TEAL if diff[i] > 0 else RUST
        ax.plot([0, diff[i]], [j, j], color=c, alpha=.78, linewidth=1.4)
        ax.scatter(diff[i], j, color=c, s=22, marker="o" if diff[i]>0 else "s", zorder=2)
        if i in cases:
            ax.annotate(f"{i:02}", (diff[i], j), xytext=(7 if diff[i]>0 else -7, 0),
                        ha="left" if diff[i]>0 else "right", va="center", fontsize=10,
                        weight="bold", textcoords="offset points")
    ax.margins(x=.16, y=.02)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=10, length=3)
    ax.set_xlabel("Stored minus affine", fontsize=11)
    ax.grid(axis="x", color=RULE, alpha=.65, zorder=-2)
    ax.set_axisbelow(True)
    fig.text(.015, .038, "Center XY slices, 48 × 48 pixels. Correlations use all 16 slices. "
             "A higher score does not establish label accuracy.", fontsize=10.5, color=MUTED)
    fig.text(.015, .010, "Vesuvius Challenge CT and registrations    ·    CC BY-NC 4.0", fontsize=9, color=MUTED)
    finish(fig, out / "alignment.png")


def color(rgb, mask, value, alpha):
    c = np.array(matplotlib.colors.to_rgb(value))
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * c


def fibers(scores, bank, out, all_cases=False):
    active = [r["i"] for r in scores if r["foreground"] > 0]
    ordered = sorted(active, key=lambda i: scores[i]["affine_labels"])
    cases = active if all_cases else [ordered[-1], ordered[len(ordered)//2], ordered[0]]
    height = 2.03 * len(cases) + 2.56
    fig = plt.figure(figsize=(11.65, height))
    top = lambda h: 1 - h / height
    fig.text(.015, top(.36), "PHercParis4    /    Fiber labels on the native grid",
             fontsize=20, weight="bold")
    detail = ("All crops with a nonzero transferred label, in holdout order." if all_cases else
              "Largest, median and smallest disagreement among the 11 crops with transferred foreground.")
    fig.text(.015, top(.74), detail, fontsize=12.5, color=MUTED)
    fig.legend(handles=[
        Patch(facecolor=MARK, label="Fiber label"),
        Patch(facecolor=ADD, label="Only with deformation"),
        Patch(facecolor=LOSE, label="Only with affine"),
    ], frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(.006, top(.83)),
        handlelength=1.25, columnspacing=2.1, fontsize=11)
    grid = fig.add_gridspec(len(cases), 4, left=.154, right=.984, bottom=.75/height,
                            top=top(1.79), wspace=.04, hspace=.1)
    for j, i in enumerate(cases):
        ct, flat, full, _, _ = bank[i]
        counts = (full > 0).sum(axis=(1, 2))
        k = int(np.searchsorted(counts.cumsum(), counts.sum()/2))
        g = gray(ct[k], ct)
        flat, full = flat[k] > 0, full[k] > 0
        for col, label in enumerate(["Native CT", "Affine only", "Deformation + affine", "Difference"]):
            ax = fig.add_subplot(grid[j, col])
            rgb = np.stack([g, g, g], axis=2)
            if col in (1, 2):
                color(rgb, flat if col == 1 else full, MARK, .67)
            if col == 3:
                rgb *= .60
                color(rgb, full & ~flat, ADD, .98)
                color(rgb, flat & ~full, LOSE, .98)
            picture(ax, rgb)
            if j == 0:
                ax.set_title(label, fontsize=11.4, weight="bold", pad=10)
            if col == 0:
                ax.text(-.09, .64, f"Case {i:02}", transform=ax.transAxes, fontsize=12,
                        ha="right", weight="bold")
                ax.text(-.09, .50, f"Slice offset {k}", transform=ax.transAxes, fontsize=10,
                        color=MUTED, ha="right")
                ax.text(-.09, .36, f"{scores[i]['affine_labels']:,} flips", transform=ax.transAxes,
                        fontsize=11, ha="right")
    fig.text(.015, .37/height, "Each row shows the slice at median foreground depth. "
             "Flip counts use the entire 32 × 64 × 64 crop.", fontsize=10.5, color=MUTED)
    fig.text(.015, .09/height, "Vesuvius Challenge    ·    PHercParis4 CT and S1A fiber labels    ·    "
             "EduceLab-Scrolls    ·    CC BY-NC 4.0", fontsize=9, color=MUTED)
    finish(fig, out / ("fibers-all.png" if all_cases else "fibers.png"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.source / "views.npz", allow_pickle=False) as data:
        alignment(jsonl(args.source / "alignment.jsonl"), data["august"], args.out)
        for all_cases in [False, True]:
            fibers(jsonl(args.source / "fibers.jsonl"), data["paris"], args.out, all_cases)


if __name__ == "__main__":
    main()
