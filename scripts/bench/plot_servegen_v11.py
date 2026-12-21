"""Render paired ServeGen policy maps from the audited scores."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

POLICIES = ("AA", "AS", "SA", "SS", "warm", "uniboost")
SHORT = {"uniboost": "UB", "warm": "UBγ"}
INK = "#172c41"


def panel(ax, records, title):
    rows = sorted(
        records, key=lambda r: (float(r["gamma"]), r["profile"], r["load"] == "high")
    )
    ax.set(xlim=(-2.7, 8.1), ylim=(len(rows) + 0.1, -2.2))
    ax.axis("off")

    def label(x, y, text, **kwargs):
        ax.text(x, y, text, ha="center", va="center", **kwargs)

    ax.text(-2.65, -1.46, title, size=15, color=INK, weight="bold")
    for i, k in enumerate(("客户", "γ", "负载", *POLICIES, "种子 1", "种子 2")):
        label(
            (-2.15, -1.13, -0.3)[i] if i < 3 else i - 2.5,
            -0.53,
            SHORT.get(k, k),
            size=10,
            color=INK,
            weight="bold",
        )
    for i, r in enumerate(rows):
        y = i + 0.5
        if i % 2 == 0:
            ax.axhline(i, color="#b6c8d2", lw=0.75)
            label(-2.15, i + 1, r["profile"].split("_")[2], size=11, color=INK)
            label(-1.13, i + 1, f"{float(r['gamma']):.2f}", size=10, color=INK)
        label(-0.3, y, {"low": "低", "high": "高"}[r["load"]], size=10, color=INK)
        for j, method in enumerate(POLICIES):
            v = (float(r[method]) - float(r["uniboost"])) * 1000
            saturation = np.tanh(abs(v) / 32)
            base = np.array(mpl.colors.to_rgb("#007664" if v > 0 else "#b74522"))
            color = base * saturation + (1 - saturation) * np.array([0.94, 0.96, 0.97])
            top = max(float(r[k]) for k in POLICIES) - float(r[method]) <= 1e-8
            ax.add_patch(
                Rectangle(
                    (j + 0.035, i + 0.04),
                    0.93,
                    0.92,
                    facecolor=color,
                    edgecolor=INK if top else "none",
                    lw=1.25,
                )
            )
            s = (
                "0"
                if abs(v) < 0.00001
                else (f"{v:+.1f}" if abs(v) >= 0.05 else ("+ε" if v > 0 else "−ε"))
            )
            label(j + 0.5, y, s, size=9.4, color="white" if saturation > 0.70 else INK)
        for j, m in enumerate((r["win0"], r["win1"])):
            label(
                j + 6.5,
                y,
                SHORT.get(m, m),
                size=10,
                color=INK if int(r["common_winner"]) else "#a93917",
            )
    ax.axhline(len(rows), color="#b6c8d2", lw=0.75)


def plot(root, out):
    with (root / "map.csv").open() as f:
        rows = list(csv.DictReader(f))
    mpl.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "svg.fonttype": "none",
            "svg.hashsalt": "sg11",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.8))
    fig.subplots_adjust(left=0.024, right=0.99, bottom=0.14, top=0.90, wspace=0.055)
    for ax, split, title in zip(
        axes, ("teacher", "validation"), ("教师客户", "留出客户"), strict=True
    ):
        panel(ax, [r for r in rows if r["split"] == split], title)
    fig.text(
        0.025,
        0.936,
        "分离部署  /  同一分布的两次采样下，哪种策略占优？",
        size=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.025,
        0.080,
        "格内为相对 UniBoost 的平均回报差 × 1000。绿色为正，橙色为负，ε 表示幅度小于 0.05。深框标出行内最优（含并列）。",
        size=11,
        color=INK,
    )
    fig.text(
        0.025,
        0.038,
        "两字母依次表示 P、D 池。A 按到达顺序，S 优先短任务。UB 为原生 UniBoost，UBγ 用独立历史初始化。各次采样列展示一个最优策略，红字表示两次无共同最优。",
        size=11,
        color=INK,
    )
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("experiment_logs/serving/policy_bench/servegen_v11"),
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    plot(a.root, a.out or a.root / "map.svg")
