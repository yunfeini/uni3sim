"""Plot external windows without averaging across loads or sources."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SOURCES = {
    "burstgpt2_full": "BurstGPT2",
    "burstgpt3_full": "BurstGPT3",
    "azure_full": "Azure",
}
METRICS = [
    ("e2e_mean_s", "平均 E2E", 1),
    ("e2e_p99_s", "E2E P99", 1),
    ("output_token_throughput_per_s", "输出吞吐量", -1),
]


def plot(root, out, reference="risk"):
    values = {}
    with (root / "external.csv").open() as f:
        for r in csv.DictReader(f):
            key = (
                r["dataset"],
                int(r["start"]),
                r["load"],
                r["scenario"],
                int(r["queues"]),
                r["policy"],
            )
            if key in values:
                raise ValueError("duplicate cell")
            values[key] = r
    starts = sorted({k[1] for k in values})
    cols = [(d, w, l) for d in SOURCES for w in starts for l in ("low", "high")]
    rows = [(s, q) for s in ("pd_disagg", "colocated") for q in (1, 2)]

    def delta(c, r, k):
        return 100 * (
            float(values[(*c, *r, "joint")][k]) / float(values[(*c, *r, reference)][k])
            - 1
        )

    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 10,
            "text.color": "#153249",
            "xtick.color": "#35546e",
            "ytick.color": "#35546e",
            "svg.fonttype": "none",
            "svg.hashsalt": "servegen10",
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.4), layout="constrained")
    cmap = LinearSegmentedColormap.from_list(
        "effect", ["#077563", "#f3f6f9", "#af4535"]
    )
    title = {"risk": "V9", "plain": "V10 无约束版", "v19": "V19"}[reference]
    fig.suptitle(
        f"V10 联合风险 Actor 相对 {title} 的变化（%）", weight="bold", fontsize=16
    )
    for ax, (k, heading, sign) in zip(axes, METRICS, strict=True):
        data = np.array([[delta(c, r, k) for c in cols] for r in rows])
        color = np.tanh(sign * data / 5)
        ax.imshow(color, aspect="auto", cmap=cmap, vmin=-1, vmax=1)
        ax.set_title(heading, loc="left", weight="bold", pad=10)
        for (i, j), v in np.ndenumerate(data):
            ax.text(
                j,
                i,
                "0" if abs(v) < 0.005 else f"{v:+.2f}",
                fontsize=9,
                va="center",
                ha="center",
                color="white" if abs(color[i, j]) > 0.62 else "#19384c",
            )
        for j in range(2, len(cols), 2):
            ax.axvline(j - 0.5, color="white", lw=4 if j % 4 == 0 else 1.5)
        ax.axhline(1.5, color="white", lw=3)
        ax.set_xticks(
            range(len(cols)),
            [f"{w} · {'低' if l == 'low' else '高'}" for _, w, l in cols],
            fontsize=9,
        )
        ax.set_yticks(range(4), ["分离 Q1", "分离 Q2", "共置 Q1", "共置 Q2"])
        for j, source in enumerate(SOURCES.values()):
            ax.text(
                (j + 0.5) / 3,
                1.05,
                source,
                ha="center",
                va="bottom",
                transform=ax.transAxes,
                weight="bold",
            )
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel(
        "窗口起点 · 负载强度     /     绿色表示改善，红色表示退化，绝对变化小于 0.005% 显示为 0",
        labelpad=10,
        color="#35546e",
    )
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--reference", choices=["risk", "plain", "v19"], default="risk")
    a = p.parse_args()
    plot(a.root, a.out or a.root / f"external_vs_{a.reference}.svg", a.reference)
