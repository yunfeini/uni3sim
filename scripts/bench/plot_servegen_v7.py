"""Show paired latency effects by deployment, replica count and stream."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def values(root, prefix="", policy="online_actor", reference="split_ppo"):
    cells = {}
    for q in (1, 2):
        with (root / f"{prefix}q{q}_comparison.csv").open() as f:
            for r in csv.DictReader(f):
                k = (q, r["scenario"], r["dataset"])
                cells.setdefault(k, {})[r["policy"]] = r
    streams = sorted(
        {k[2] for k in cells}, key=lambda d: (int(d.split("_")[2]), d.endswith("_high"))
    )
    axes = [(q, s) for s in ("pd_disagg", "colocated") for q in (1, 2)]

    def diff(q, s, ds, k):
        v = cells[q, s, ds]
        return 100 * (float(v[policy][k]) / float(v[reference][k]) - 1)

    return streams, [
        np.array([[diff(q, s, d, k) for d in streams] for q, s in axes])
        for k in ("e2e_mean_s", "e2e_p99_s")
    ]


def plot(
    root, out, *, heading="V7 在线 actor 相对 V6 独立 PPO 的延迟变化（%）", **comparison
):
    streams, matrices = values(root, **comparison)
    labels = [
        f"{ds.split('_')[2]} · {'高' if ds.endswith('_high') else '低'}"
        for ds in streams
    ]
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 10,
            "text.color": "#18334c",
            "xtick.color": "#35546e",
            "ytick.color": "#35546e",
            "svg.fonttype": "none",
            "svg.hashsalt": "servegen7",
        }
    )
    cmap = LinearSegmentedColormap.from_list("delta", ["#087568", "#f2f6fa", "#b14833"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.55), layout="constrained")
    fig.suptitle(heading, weight="bold", fontsize=15)
    for ax, mat, title in zip(axes, matrices, ("平均 E2E", "E2E P99"), strict=True):
        colors = np.tanh(mat / 5.0)
        ax.imshow(colors, aspect="auto", vmin=-1, vmax=1, cmap=cmap)
        ax.set_title(title, loc="left", weight="bold", pad=9)
        for (i, j), v in np.ndenumerate(mat):
            msg = "0" if abs(v) < 0.005 else f"{v:+.2f}"
            ax.text(
                j,
                i,
                msg,
                va="center",
                ha="center",
                fontsize=9,
                color="white" if abs(colors[i, j]) > 0.64 else "#19384c",
            )
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set_yticks(range(4), ["分离 Q1", "分离 Q2", "共置 Q1", "共置 Q2"])
        for j in range(2, len(labels), 2):
            ax.axvline(j - 0.5, color="white", lw=2)
        ax.axhline(1.5, color="white", lw=3)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[1].set_xlabel(
        "客户编号 · 到达强度     /     绿色为下降，红色为上升，绝对变化小于 0.005% 显示为 0",
        labelpad=12,
        color="#35546e",
    )
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("experiment_logs/serving/policy_bench/servegen_v7"),
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    plot(a.root, a.out or a.root / "latency.svg")
