"""Typeset the vector figures from analyzed records or the exact enumeration."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from scripts.report import (
    BRIEF,
    DATA,
    FULL,
    GRID,
    JOINT,
    MARKS,
    PAPER,
    SHARED,
    SPARSE,
    SUMMARY,
    TUNED,
    Data,
)

INK = "#1E2D3A"
SEA = "#006F73"
DEEP = "#0C555D"
RUST = "#C04B1D"
GOLD = "#B48222"
BLUE = "#3865A4"
GRAY = "#5D6D79"
RULE = "#CAD5D8"
FAINT = "#ECF2F1"
TINT = "#B9E3DD"

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.65,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "lines.solid_capstyle": "round",
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
    }
)


def save(fig, dir, name):
    f = dir / (name + ".pdf")
    fig.savefig(
        f, metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None}
    )
    plt.close(fig)
    print(f)


def panel(fig, x, y, letter, title, size=8.8):
    fig.text(x, y, letter, ha="left", va="center", weight="bold", size=size, color=SEA)
    fig.text(
        x + 0.139 / fig.get_figwidth(),
        y,
        title,
        ha="left",
        va="center",
        weight="bold",
        size=size,
    )


def plain(fig, box):
    ax = fig.add_axes(box)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return ax


def overview(d, out):
    fig = plt.figure(figsize=(6.98, 1.47))
    panel(fig, 0, 0.93, "A", "One round trip")
    panel(fig, 0.322, 0.93, "B", "A possible correction")
    panel(fig, 0.646, 0.93, "C", "Calls per 100 tokens")
    for x in (0.299, 0.626):
        fig.add_artist(Line2D([x, x], [0.06, 0.985], lw=0.6, color=RULE))
    a = plain(fig, [0.006, 0.025, 0.27, 0.79])
    for x, where in [(0.105, "Client"), (0.89, "Server")]:
        a.text(x, 0.925, where, weight="bold", size=8.15, ha="center")
        a.plot([x, x], [0.08, 0.83], lw=1.2, color=RULE)
        a.scatter([x, x], [0.70, 0.27], s=11, color=INK, zorder=4)
    for y, text, detail, left, right, c in [
        (0.70, "16 bytes", "4 IDs + prior choice", 0.125, 0.87, INK),
        (0.27, "112 bytes", "4 packets + bonus", 0.87, 0.125, SEA),
    ]:
        a.add_patch(
            FancyArrowPatch(
                (left, y),
                (right, y),
                mutation_scale=9,
                arrowstyle="-|>",
                color=c,
                lw=1.15,
            )
        )
        a.text(0.497, y + 0.052, text, size=8.15, ha="center", weight="bold", c=c)
        a.text(0.497, y - 0.135, detail, size=7.05, ha="center", c=GRAY)
    b = fig.add_axes([0.327, 0.19, 0.279, 0.615])
    x = np.arange(5)
    p = [0.35, 0.10, 0.25, 0.20, 0.10]
    q = [0.44, 0.18, 0.08, 0.12, 0.18]
    b.bar(x, p, 0.76, facecolor=TINT, edgecolor=DEEP, lw=0.68, zorder=2)
    for i, v in enumerate(q):
        b.plot(
            [i - 0.385, i + 0.385],
            [v, v],
            color=RUST,
            lw=1.55,
            solid_capstyle="butt",
            zorder=3,
        )
    for i, height in [(0, 0.105), (1, 0.05), (3, 0.056), (4, 0.054)]:
        b.plot(
            i,
            height,
            "o",
            markerfacecolor="white",
            markeredgecolor=GRAY,
            markersize=4.1,
            mew=0.9,
            zorder=5,
        )
    b.plot(
        2,
        0.178,
        "o",
        markerfacecolor=SEA,
        mew=0.65,
        markeredgecolor="white",
        markersize=6.5,
        zorder=5,
    )
    b.annotate(
        "Hit",
        xy=(2.01, 0.188),
        xytext=(2.65, 0.365),
        fontsize=7.85,
        weight="bold",
        c=DEEP,
        arrowprops={
            "arrowstyle": "-",
            "lw": 0.7,
            "color": SEA,
            "shrinkB": 3,
            "shrinkA": 1,
        },
        ha="left",
    )
    b.set(
        xlim=(-0.55, 4.55),
        ylim=(0, 0.47),
        xticks=x,
        xticklabels=list("ABCDE"),
        yticks=[],
    )
    b.tick_params(axis="x", length=0, pad=2.2)
    b.spines["left"].set_visible(False)
    fig.add_artist(
        Rectangle(
            (0.34, 0.008),
            0.016,
            0.047,
            transform=fig.transFigure,
            fc=TINT,
            ec=DEEP,
            lw=0.62,
        )
    )
    fig.text(0.363, 0.032, "Target", va="center", size=7.35)
    fig.add_artist(Line2D([0.483, 0.501], [0.032, 0.032], color=RUST, lw=1.65))
    fig.text(0.51, 0.032, "Draft", va="center", size=7.35)
    c = plain(fig, [0.646, 0.0, 0.349, 0.81])
    rows = [
        ("Shared", SHARED, GRAY),
        ("Marks", MARKS, BLUE),
        ("Counts", JOINT, SEA),
        ("Full", FULL, INK),
    ]
    for j, (label, metric, color) in enumerate(rows):
        y = 0.868 - 0.223 * j
        rate = d.rate("pool", metric)
        c.text(
            0.005,
            y,
            label,
            size=8,
            ha="left",
            va="center",
            c=color,
            weight="bold" if metric == JOINT else "normal",
        )
        c.plot([0.31, 0.806], [y, y], color=RULE, lw=1)
        xp = 0.31 + 0.496 * (rate - 32.20) / 2.10
        c.plot(
            xp,
            y,
            "o" if metric != FULL else "D",
            markerfacecolor=color,
            markeredgecolor="white",
            mew=0.6,
            markersize=6.9 if metric == JOINT else 5.6,
        )
        c.text(
            0.997,
            y,
            f"{rate:.2f}",
            ha="right",
            va="center",
            size=8,
            weight="bold" if metric == JOINT else "normal",
            c=color,
        )
    c.text(0.558, 0.005, "Fewer calls  ←", va="bottom", ha="center", c=GRAY, size=7)
    save(fig, out, "overview")


def two_calls(out):
    audit = json.loads((DATA / "audit/iterations.json").read_text())
    trial = next(t for t in audit if t["d"] == "1/100")
    fig = plt.figure(figsize=(3.41, 1.82))
    a = fig.add_axes([0.132, 0.23, 0.84, 0.712])
    for k in [0, 0.25, 0.5, 0.75, 1]:
        a.axhline(k, color=FAINT, lw=0.7, zorder=0)
    for key, label, color, off, mark in [
        ("full", "Full block", INK, -0.1, "o"),
        ("short", "Short first call", SEA, 0.1, "s"),
    ]:
        values = trial["distribution"][key]
        xs = np.arange(5, 11)
        survival = [
            sum(float(Fraction(y)) for x, y in values.items() if int(x) >= v)
            for v in xs
        ]
        a.plot(
            xs + off,
            survival,
            marker=mark,
            ms=4.2,
            mec="white",
            mew=0.45,
            lw=1.3,
            color=color,
            label=label,
        )
    a.set(
        ylim=(-0.035, 1.07),
        xlim=(4.68, 10.34),
        xticks=np.arange(5, 11),
        yticks=[0, 0.25, 0.5, 0.75, 1],
        yticklabels=["0", ".25", ".50", ".75", "1"],
    )
    a.tick_params(pad=1.5)
    a.set_xlabel("Output length reached in two calls", labelpad=2.6, fontsize=7.7)
    a.set_ylabel("Probability", labelpad=2, fontsize=7.7)
    a.text(7.42, 0.84, "Short first call", c=SEA, fontsize=7.7, weight="bold")
    a.plot([7.46, 7.23], [0.81, 0.545], color=SEA, lw=0.75)
    a.text(5.43, 0.073, "Full block", c=INK, weight="bold", fontsize=7.7)
    a.plot([6.76, 7.12], [0.112, 0.225], color=INK, lw=0.75)
    save(fig, out, "two-calls")


def effect(ax, y, row, c, marker):
    x = row.estimate
    ax.plot([row.lo, row.hi], [y, y], lw=1.25, color=c)
    ax.scatter(
        x, y, s=17, edgecolor="white", marker=marker, linewidth=0.42, color=c, zorder=4
    )


def comparison(d, out):
    fig = plt.figure(figsize=(7.03, 2.03))
    pairs = d.pairs
    count = len(pairs)
    panel(fig, 0, 0.928, "A", "What does the count packet save?")
    panel(fig, 0.514, 0.928, "B", "Saved calls over sparse transmission")
    for first, x, width in [(True, 0.122, 0.335), (False, 0.551, 0.435)]:
        ax = fig.add_axes([x, 0.204, width, 0.56])
        if first:
            tiers = [
                (JOINT, SHARED, SEA, "o", "vs. shared sampling"),
                (JOINT, MARKS, BLUE, "s", "vs. marks"),
            ]
        else:
            tiers = [
                (JOINT, SPARSE, GRAY, "D", "Default policies"),
                (TUNED, GRID, SEA, "o", "Both calibrated"),
            ]
        mm = [0]
        for j, (base, other, col, mark, label) in enumerate(tiers):
            for i, p in enumerate(pairs):
                row = d.delta(p, base, other)
                effect(ax, count - 1 - i + 0.125 - (0.25 * j), row, col, mark)
                mm += [row.lo, row.hi]
            ax.scatter([], [], label=label, marker=mark, s=17, color=col)
        a, b = min(mm), max(mm)
        mx = max(abs(a), abs(b))
        ax.set_ylim(-0.55, count - 0.45)
        ax.set_xlim(a - 0.045 * mx, b + 0.045 * mx)
        ax.set_yticks(
            range(count), [BRIEF[p] for p in reversed(pairs)] if first else []
        )
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines["left"].set_visible(False)
        if count > 4:
            ax.axhline(count - 4.5, color=RULE, lw=0.75, ls=(0, (3, 2)))
        ax.grid(axis="x", color=FAINT, linewidth=0.75)
        ax.axvline(0, color=GRAY, lw=0.7)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=2,
            columnspacing=0.85,
            handlelength=0.75,
            handletextpad=0.35,
            borderaxespad=0,
            fontsize=7.2,
        )
        ax.set_xlabel("Calls per 100 tokens", size=7.6, labelpad=2)
    save(fig, out, "comparison")


def edits(d, out):
    fig = plt.figure(figsize=(7.05, 2.1))
    panel(fig, 0, 0.925, "A", "Keep the leading six tokens")
    panel(fig, 0.515, 0.925, "B", "Sharpen the draft at full support")
    pairs = d.pairs
    count = len(pairs)
    for j, (metric, x, w) in enumerate(
        [("hard", 0.122, 0.34), ("temp70", 0.572, 0.407)]
    ):
        a = fig.add_axes([x, 0.205, w, 0.553])
        net = []
        for k, (side, color, label) in enumerate(
            [("tail", RUST, "Tail"), ("head", SEA, "Head")]
        ):
            vals = np.array([d.diagnostic(p, metric + "_" + side) for p in pairs])
            a.barh(
                np.arange(count)[::-1], vals, 0.55, color=color, label=label, alpha=0.86
            )
            net.append(vals)
        y = np.arange(count)[::-1]
        a.scatter(
            net[0] + net[1],
            y,
            s=23,
            marker="D",
            lw=0.6,
            facecolor=INK,
            edgecolor="white",
            zorder=4,
            label="Net saving",
        )
        a.axvline(0, color=INK, lw=0.75)
        a.set(
            ylim=(-0.51, count - 0.49), xlim=(-3.25, 2.35) if not j else (-1.85, 1.95)
        )
        a.set_yticks(range(count), [BRIEF[p] for p in reversed(pairs)] if not j else [])
        a.tick_params(axis="y", length=0, pad=4)
        a.spines["left"].set_visible(False)
        a.grid(axis="x", color=FAINT, lw=0.7)
        a.set_xlabel("Calls saved per 100 tokens", size=7.65, labelpad=2)
        handles, labels = a.get_legend_handles_labels()
        ix = [labels.index(k) for k in ("Tail", "Head", "Net saving")]
        a.legend(
            [handles[i] for i in ix],
            [labels[i] for i in ix],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.003),
            ncol=3,
            columnspacing=1,
            handlelength=0.95,
            handletextpad=0.39,
            borderaxespad=0,
            fontsize=7.25,
        )
    save(fig, out, "edits")


def live(d, out):
    fig = plt.figure(figsize=(7.05, 2.25))
    modules = [
        ("shared", "Shared"),
        ("sparse_block", "Sparse"),
        ("packet", "Token"),
        ("block", "Marks"),
        ("block_hist", "Counts"),
        ("server", "Stream"),
    ]
    panel(fig, 0, 0.94, "A", "Time spent by the server")
    panel(fig, 0.515, 0.94, "B", "Time to receive the output")
    for idx, (key, x, width) in enumerate(
        [("device_ms", 0.10, 0.35), ("decode_ms", 0.548, 0.41)]
    ):
        a = fig.add_axes([x, 0.20, width, 0.612])
        largest = 0
        for j, (mode, label) in enumerate(modules):
            row = d.live.loc[("joint", mode, key)]
            y = len(modules) - j - 1
            color = SEA if mode == "block_hist" else RUST if mode == "server" else GRAY
            a.plot([0, row.estimate], [y, y], lw=1.9, color=RULE)
            effect(a, y, row, color, "o")
            largest = max(largest, row.hi)
        for j, (mode, label) in enumerate(modules):
            row = d.live.loc[("joint", mode, key)]
            a.text(
                row.hi + largest * 0.03,
                len(modules) - j - 1,
                f"{row.estimate:.1f}",
                c=SEA if mode == "block_hist" else RUST if mode == "server" else GRAY,
                va="center",
                ha="left",
                fontsize=7.4,
            )
        a.set(ylim=(-0.6, len(modules) - 0.35), xlim=(0, 1.24 * largest))
        a.set_yticks(
            range(len(modules)), [s for m, s in reversed(modules)] if not idx else []
        )
        a.tick_params(axis="y", length=0, pad=3.5)
        a.spines["left"].set_visible(False)
        a.grid(axis="x", color=FAINT, lw=0.75)
        a.set_xlabel("Milliseconds per token", labelpad=1.85, size=7.65)
    save(fig, out, "latency")


def main(d, out):
    out.mkdir(parents=True, exist_ok=True)
    overview(d, out)
    two_calls(out)
    comparison(d, out)
    edits(d, out)
    if "joint" in d.panels:
        live(d, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=SUMMARY)
    p.add_argument("--out", type=Path, default=PAPER / "figures")
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    main(Data(a.data, a.partial), a.out)
