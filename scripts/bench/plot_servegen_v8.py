"""Latency changes for the frozen residual actor on old and fresh clients."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def values(root, stage):
    cells = {}
    with (root / f"{stage}_comparison.csv").open() as f:
        for r in csv.DictReader(f):
            client = int(r["dataset"].split("_")[2])
            key = client, r["load"], r["scenario"], r["policy"]
            if key in cells:
                raise ValueError("duplicate client cell")
            cells[key] = r
    clients = sorted({k[0] for k in cells})
    cols = [(c, level) for c in clients for level in ("low", "high")]

    def delta(client, level, scenario, metric):
        row = client, level, scenario
        v = float(cells[(*row, "updated")][metric])
        ref = float(cells[(*row, "split_ppo")][metric])
        return 100 * (v / ref - 1)

    matrix = np.array(
        [
            [delta(c, level, s, metric) for c, level in cols]
            for s in ("pd_disagg", "colocated")
            for metric in ("e2e_mean_s", "e2e_p99_s")
        ]
    )
    return [f"{c} · {'低' if level == 'low' else '高'}" for c, level in cols], matrix


def plot(root, out):
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 10,
            "text.color": "#18334c",
            "xtick.color": "#35546e",
            "ytick.color": "#35546e",
            "svg.fonttype": "none",
            "svg.hashsalt": "servegen8",
        }
    )
    cmap = LinearSegmentedColormap.from_list("delta", ["#087568", "#f2f6fa", "#b14833"])
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), layout="constrained")
    fig.suptitle(
        "V8 在线 actor 相对 V6 独立 PPO 的 E2E 变化（%）", weight="bold", fontsize=15
    )
    stages = [
        ("q1", "原验证客户 · Q1"),
        ("q2", "原验证客户 · Q2"),
        ("fresh", "新增验证客户 · Q1"),
        ("fresh_q2", "新增验证客户 · Q2"),
    ]
    for ax, (stage, title) in zip(axes, stages, strict=True):
        labels, mat = values(root, stage)
        colors = np.tanh(mat / 4.0)
        ax.imshow(colors, aspect="auto", vmin=-1, vmax=1, cmap=cmap)
        ax.set_title(title, loc="left", weight="bold", pad=7)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(
                j,
                i,
                "0" if abs(v) < 0.005 else f"{v:+.2f}",
                va="center",
                ha="center",
                fontsize=9,
                color="white" if abs(colors[i, j]) > 0.64 else "#19384c",
            )
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set_yticks(range(4), ["分离均值", "分离 P99", "共置均值", "共置 P99"])
        for j in range(2, len(labels), 2):
            ax.axvline(j - 0.5, color="white", lw=2)
        ax.axhline(1.5, color="white", lw=3)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel(
        "客户编号 · 到达强度     /     绿色为下降，红色为上升，绝对变化小于 0.005% 显示为 0",
        labelpad=10,
        color="#35546e",
    )
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("experiment_logs/serving/policy_bench/servegen_v8"),
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    plot(a.root, a.out or a.root / "latency.svg")
