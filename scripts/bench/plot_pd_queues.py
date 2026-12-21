"""Static readouts of the audited queue sweep. Run after report_pd_queues."""

from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from sweep_pd_queues import CAP, LIMITS, LOADS, METHODS, QUEUES, ROOT

names = ["FCFS", "SJF", "SRPT", "UniBoost", *METHODS[4:]]
sources = dict(zip(CAP, ["Azure", "BurstGPT2", "BurstGPT3"], strict=True))
labels = {
    "e2e_mean_ms": "Mean E2E   /   ms",
    "e2e_p99_ms": "P99 E2E   /   ms",
    "ttft_mean_ms": "Mean TTFT   /   ms",
    "tpot_mean_ms": "Mean TPOT   /   ms",
    "wall_tps": "Output   /   tokens per second",
}
cmap = LinearSegmentedColormap.from_list(
    "benefit", ["#a93915", "#f7baa1", "#f7f8f9", "#87d3cb", "#006057"]
)
ink = "#152b42"
plt.rcParams.update(
    {
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "white",
        "font.size": 10,
        "pdf.fonttype": 42,
    }
)


def matrix(ax, values, benefit, cols, rows, fmt, scale=25, fs=9):
    assert np.isfinite(values).all() and np.isfinite(benefit).all()
    ax.imshow(benefit, aspect="auto", cmap=cmap, vmin=-scale, vmax=scale)
    ax.set_xticks(range(len(cols)), cols, fontsize=fs + 1)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows, fontsize=fs + 1)
    ax.tick_params(length=0, pad=7)
    for (i, j), v in np.ndenumerate(values):
        col = "white" if abs(benefit[i, j]) > scale * 0.77 else ink
        ax.text(j, i, fmt(v), ha="center", va="center", fontsize=fs, color=col)
    for i in range(1, len(rows)):
        ax.axhline(i - 0.5, color="white", lw=2 if i % 3 == 0 else 0.5)
    for i in range(1, len(cols)):
        ax.axvline(i - 0.5, color="white", lw=1)


def heading(fig, title, subtitle):
    fig.text(
        0.05,
        0.95,
        "UNI3SIM      /      PD DISAGGREGATION      /      QWEN3-4B",
        fontsize=10,
        weight="bold",
        color="#006057",
    )
    fig.text(0.05, 0.89, title, fontsize=21, weight="bold")
    fig.text(0.05, 0.85, subtitle, fontsize=11)
    fig.text(
        0.05,
        0.028,
        "Native simulation   /   24 warm-up + 120 measured per cell   /   Q = PD pairs   /   K = slots per pool   /   Timing projections for development only",
        fontsize=9,
        color="#52677c",
    )


def overview(summary):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.subplots_adjust(
        top=0.735, bottom=0.09, left=0.105, right=0.975, hspace=0.60, wspace=0.25
    )
    heading(
        fig,
        "Frozen policies vs. four baselines",
        "Equal-weight mean of 81 paired percentage changes.   Teal = better, orange = worse.   Colors saturate at ±15%.",
    )
    for j, ax in enumerate(axes.flat):
        frame = (
            summary[summary.baseline == METHODS[j]]
            .set_index("method")
            .loc[list(METHODS[4:])]
        )
        arr = frame[[k + "_pct" for k in labels]].values
        matrix(
            ax,
            arr,
            arr * [-1, -1, -1, -1, 1],
            ["Mean ↓", "P99 ↓", "TTFT ↓", "TPOT ↓", "Tok/s ↑"],
            names[4:],
            lambda x: f"{x:+.2f}%",
            15,
            10,
        )
        ax.set_title(
            "vs. " + names[j], loc="left", weight="bold", fontsize=13, pad=36, color=ink
        )
    return fig


def detail(frame, ds, key):
    fig, axes = plt.subplots(1, 3, figsize=(18, 8.5))
    fig.subplots_adjust(top=0.735, bottom=0.105, left=0.065, right=0.98, wspace=0.08)
    heading(
        fig,
        sources[ds] + "     /     " + labels[key],
        "Numbers are absolute values.   Color = change vs. FCFS at the same Q and K.   Teal = better, orange = worse, saturated at ±25%.",
    )
    ordering = list(product(QUEUES, LIMITS))
    for j, (ax, (level, ratio)) in enumerate(zip(axes, LOADS.items(), strict=True)):
        table = frame[(frame.load == level) & (frame.source == ds)].pivot(
            index=["queues", "limit"], columns="method", values=key
        )
        values = table.loc[ordering, list(METHODS)].to_numpy()
        gains = (values / values[:, 0, None] - 1) * (100 if key == "wall_tps" else -100)
        matrix(
            ax,
            values,
            gains,
            names,
            [f"Q{q}   K{k}" if j == 0 else "" for q, k in ordering],
            lambda x: f"{x:.2f}" if x < 100 else f"{x:.1f}" if x < 1000 else f"{x:.0f}",
            fs=8,
        )
        ax.set_title(
            f"{level.upper()}     /     {ratio:g}x nominal slot load",
            loc="left",
            color=ink,
            pad=34,
            weight="bold",
            fontsize=12,
        )
    return fig


def main():
    cells = pd.read_csv(ROOT / "cells.csv")
    test = cells[cells.period == "test"]
    assert len(test) == 648
    summary = pd.read_csv(ROOT / "summary.csv")
    with PdfPages(ROOT / "queue_sweep.pdf") as pdf:
        fig = overview(summary)
        pdf.savefig(fig)
        fig.savefig(ROOT / "overview.png", dpi=160)
        plt.close(fig)
        for ds in CAP:
            for key in labels:
                fig = detail(test, ds, key)
                pdf.savefig(fig)
                fig.savefig(ROOT / f"{ds}_{key}.png", dpi=135)
                plt.close(fig)


if __name__ == "__main__":
    main()
