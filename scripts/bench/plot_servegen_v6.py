"""Plot waiting-time contributions with units kept separate from reward."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(root, out):
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#becdd9",
            "text.color": "#18334c",
            "axes.labelcolor": "#34546f",
            "xtick.color": "#425a73",
            "ytick.color": "#425a73",
            "svg.fonttype": "none",
            "svg.hashsalt": "servegen6",
        }
    )
    with (root / "handoff_effects.csv").open() as f:
        rows = list(csv.DictReader(f))
    case = next(r for r in rows if r["contrast"] == "local_minus_frozen")
    pairs = [r for r in rows if r["contrast"] == "interaction"]
    fields = ("kv_wait_mean_s", "d_wait_mean_s", "d_run_mean_s", "link_wait_mean_s")
    labels = ("KV 交接等待", "D 排队", "D 完工跨度", "链路等待")
    colors = ("#087f77", "#375da3", "#7c8fa1", "#7c8fa1")
    fig, (ax, bx) = plt.subplots(
        1, 2, width_ratios=[0.9, 1.45], figsize=(12, 5.1), layout="constrained"
    )
    a = np.array([float(case[k]) * 1000 for k in fields])
    ax.barh(np.arange(4), a, color=colors, height=0.5)
    ax.set_yticks(np.arange(4), labels)
    ax.invert_yaxis()
    ax.set_xlim(-2, 36)
    ax.set_xlabel("局部校准减冻结先验（毫秒）")
    ax.set_title("客户 35 低强度下的平均延迟变化", loc="left", weight="bold", pad=34)
    for j, v in enumerate(a):
        ax.text(max(v, 0) + 0.7, j, f"{v:+.2f}", va="center", weight="bold")
    ax.text(0, 1.02, f"平均 E2E 变化 {a.sum():+.2f} 毫秒", transform=ax.transAxes)
    y = np.arange(len(pairs))
    for j, k in enumerate(fields[:2]):
        v = [float(row[k]) * 1000 for row in pairs]
        bx.barh(y + 0.31 * (j - 0.5), v, color=colors[j], label=labels[j], height=0.28)
    names = []
    for row in pairs:
        _, model, c, _, load = row["dataset"].split("_")
        names.append(
            f"{model[2:]} {c}  {'高' if load == 'high' else '低'}  第{int(row['index']) + 1}次"
        )
    bx.set_yticks(y, names)
    bx.invert_yaxis()
    bx.set_xlabel("切换 D 规则后，P 重排的延迟效应变化（毫秒）")
    bx.set_title("7 组已知反转中的两段等待", loc="left", weight="bold", pad=34)
    bx.legend(
        loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0
    )
    for a in (ax, bx):
        a.tick_params(axis="y", length=0)
        a.axvline(0, color="#8295a5", lw=1)
        a.set_axisbelow(True)
        a.grid(axis="x", color="#e4edf3")
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("experiment_logs/serving/policy_bench/servegen_v6"),
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    plot(args.root, args.out or args.root / "handoff.svg")
