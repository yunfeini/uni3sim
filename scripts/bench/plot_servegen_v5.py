"""A held-out client comparison and a paired downstream-effect plot."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import servegen_calibration as cal

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def plot(root, out):
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cad5e2",
            "text.color": "#162e49",
            "axes.labelcolor": "#344a63",
            "xtick.color": "#425a73",
            "ytick.color": "#425a73",
            "svg.fonttype": "none",
            "svg.hashsalt": "servegen5",
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.9), layout="constrained")
    data = read(root, "validation_scores.csv")
    scores = {
        (r["dataset"], r["method"]): float(r["crps"])
        for r in data
        if r["attained"] == "1" and r["mode"] == "native"
    }
    winner = cal.selection(root)["winner"]
    names = sorted({ds for ds, m in scores}, key=lambda ds: scores[ds, "frozen"])
    y = np.arange(len(names))
    a, b = ([scores[ds, m] for ds in names] for m in ("frozen", winner))
    left.hlines(y, a, b, color="#b7cbd7", lw=2)
    left.scatter(a, y, label="冻结先验", color="#7c8da6", s=40, zorder=3)
    left.scatter(b, y, label="局部校准", color="#007e77", s=40, zorder=3)
    labels = [
        ds.split("_")[1].replace("m-", "") + " " + ds.split("_")[2] for ds in names
    ]
    left.set_yticks(y, labels)
    left.set_xscale("log")
    left.set_xlabel("D 池入口 CRPS（对数轴，越低越好）")
    left.grid(axis="x", color="#e4ebf0")
    left.set_title("独立验证客户的分布误差", loc="left", weight="bold", pad=36)
    left.legend(
        loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0
    )
    pairs = []
    for stage, label, c, marker in (
        ("teacher", "教师", "#72819d", "o"),
        ("validation", "验证", "#006f8f", "D"),
    ):
        rows = [
            r for r in read(root, stage + "_pairs.csv") if r["informative"] == "True"
        ]
        x = [float(r["delta0"]) for r in rows]
        z = [float(r["delta1"]) for r in rows]
        pairs.extend(x + z)
        right.scatter(
            x,
            z,
            label=f"{label}（{len(x)} 组）",
            edgecolors="white",
            color=c,
            s=64,
            marker=marker,
            zorder=3,
        )
    limit = max(map(abs, pairs)) * 1.5
    right.set_xscale("symlog", linthresh=0.002)
    right.set_yscale("symlog", linthresh=0.002)
    ticks = [v for v in (-0.1, -0.01, -0.001, 0, 0.001, 0.01, 0.1) if abs(v) < limit]
    right.set_xticks(ticks, [str(v) for v in ticks])
    right.set_yticks(ticks, [str(v) for v in ticks])
    right.set(
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        xlabel="D 池按到达顺序时，P 池短输入优先的奖励差",
        ylabel="D 池按短剩余优先时，P 池短输入优先的奖励差",
    )
    right.set_box_aspect(1)
    right.axvspan(-limit, 0, 0.5, 1, color="#fff1dd")
    right.axvspan(0, limit, 0, 0.5, color="#fff1dd")
    right.axhline(0, color="#a9b6c5")
    right.axvline(0, color="#a9b6c5")
    right.plot([-limit, limit], [-limit, limit], ls="--", color="#a9b6c5", lw=1)
    right.set_title("同状态下的跨池偏好反转", loc="left", weight="bold", pad=36)
    right.legend(
        loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0
    )
    for x, y in ((0.13, 0.94), (0.64, 0.06)):
        right.text(
            x, y, "偏好反转", color="#a6530d", ha="center", transform=right.transAxes
        )
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=cal.ROOT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    plot(args.root, args.out or args.root / "validation.svg")
