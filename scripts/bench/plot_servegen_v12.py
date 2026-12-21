"""V12 holdout — applied gamma, held-out policy differences and deferral limits."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

INK = "#18344b"
COLORS = ["#2979b7", "#b65e27", "#5b4ba0", "#087956", "#b2336c", "#6d7521"]


def read(root, name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def style():
    mpl.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#acc2ce",
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "servegen12",
        }
    )


def example(root, out):
    """Illustrate a post hoc matched gamma pair from the held-out clients."""
    profiles = json.loads((root / "gauss8.json").read_text())["profiles"]
    clients = ("11", "158")
    scores = {
        (r["client"], r["method"]): float(r["reward"])
        for r in read(root, "cells")
        if r["load"] == "high"
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.69, bottom=0.27, wspace=0.31)
    fig.text(0.032, 0.88, "相同的 γ，不同的最优 D 池规则", size=19, weight="bold")
    fig.text(
        0.032,
        0.798,
        "高强度留出样本  /  历史 γ 与计分期 P 池 γ 均为 10  /  两个客户的输入都落在 256 token 桶内",
        size=11,
    )
    colors = ("#147d72", "#c05a29")
    for ax, role, label, lo, hi in zip(
        axes[:2],
        ("prefill", "decode"),
        ("输入长度", "输出长度"),
        (65, 3),
        (200, 32),
        strict=True,
    ):
        for c, color in zip(clients, colors, strict=True):
            model = profiles[c][role]
            x = np.linspace(lo, hi, 600)
            z = (np.log(x[:, None]) - model["means"]) / np.sqrt(model["variances"])
            ax.plot(
                x, ndtr(z) @ model["weights"], lw=2.5, color=color, label="客户 " + c
            )
        ax.set(xlabel=label + "（token）", xlim=(lo, hi), ylim=(0, 1.04))
        ax.set_title("Gauss8 估计的" + label + "累积分布", loc="left", size=12, pad=9)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, loc="lower right")
    ax = axes[-1]
    gains = [1000 * (scores[c, "SS"] - scores[c, "SA"]) for c in clients]
    ax.axvline(0, color=INK, lw=0.9)
    ax.barh([1, 0], gains, height=0.48, color=colors)
    for i, (v, c) in enumerate(zip(gains, colors, strict=True)):
        ax.text(
            v + np.sign(v),
            1 - i,
            f"{v:+.2f}",
            ha="left" if v > 0 else "right",
            va="center",
            color=c,
            weight="bold",
        )
    ax.set_title("D 池改用短任务优先的回报差", loc="left", size=12, pad=9)
    ax.set(xlim=(-39, 24), ylim=(-0.55, 1.55), xlabel="（SS − SA）× 1000")
    ax.set_yticks([1, 0], ["客户 11", "客户 158"])
    fig.text(
        0.035,
        0.057,
        "两组均固定 P 短输入优先。客户 11 偏好 D 短任务优先，客户 158 偏好 D 按到达顺序。两个客户的到达间隔分布也不同。",
        size=10,
    )
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)


def plot(root, out):
    gamma = read(root, "gamma")
    scores = read(root, "cells")
    actions = read(root, "choices")
    interventions = read(root, "best_interventions")
    clients = sorted({int(row["client"]) for row in actions})
    scores = {
        (int(r["client"]), r["load"], r["method"]): float(r["reward"]) for r in scores
    }
    fig, axs = plt.subplots(
        2, 2, figsize=(14, 8.8), gridspec_kw={"height_ratios": [1, 1.15]}
    )
    fig.subplots_adjust(
        left=0.07, right=0.98, top=0.852, bottom=0.16, wspace=0.20, hspace=0.53
    )
    fig.text(
        0.04,
        0.944,
        "ServeGen  /  分离部署中的策略选择与单次干预",
        size=19,
        weight="bold",
    )
    fig.text(
        0.04,
        0.903,
        "6 个留出客户  ·  每池 4 个并发位  ·  按 10 秒周期到达  ·  前 12 个周期预热，后 12 个周期计分",
        size=11,
    )
    for ax, pool, label in zip(
        axs[0],
        ["prefill-0", "decode-0"],
        ["P 池实际 γ", "D 池记录的 γ（按入队时间排序）"],
        strict=True,
    ):
        ax.set_title(label, loc="left", size=13, pad=10, weight="bold")
        ax.axvspan(0, 120, color="#edf3f6")
        ax.set_xlim(0, 234)
        ax.set_ylim(0.07, 14)
        ax.set_yscale("log")
        ax.set_xticks([0, 40, 80, 120, 160, 200, 230])
        ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        ax.set_xlabel("模拟时间（秒）")
        ax.text(7, 0.16, "预热", size=10, color="#526e83")
        curves = {}
        for c in clients:
            vals = [(0.0, 0.1)] + [
                (float(r["t"]), float(r["gamma"]))
                for r in gamma
                if int(r["client"]) == c and r["pool"] == pool and r["method"] == "UB"
            ]
            curves.setdefault(tuple(vals), []).append(c)
        for vals, ids in curves.items():
            t, y = zip(*vals, strict=True)
            label = "客户 " + "、".join(map(str, ids))
            ax.step(
                t,
                y,
                where="post",
                color=COLORS[clients.index(ids[0])],
                label=label,
                lw=1.6,
                alpha=0.86,
            )
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.52, 0.52),
        ncol=6,
        frameon=False,
    )
    ax = axs[1, 0]
    ax.set_title(
        "固定 P 短输入，D 从到达顺序改为短任务优先",
        loc="left",
        size=12,
        pad=12,
        weight="bold",
    )
    ys = np.arange(len(clients))
    ax.set_yticks(ys, [str(c) for c in clients])
    ax.axvline(0, color=INK, lw=0.8)
    for i, (level, name, color) in enumerate(
        [("low", "低强度", "#7cc8b6"), ("high", "高强度", "#116759")]
    ):
        values = [
            1000 * (scores[c, level, "SS"] - scores[c, level, "SA"]) for c in clients
        ]
        ax.barh(ys + (i - 0.5) * 0.36, values, height=0.32, color=color, label=name)
    ax.invert_yaxis()
    ax.set_xlabel("回报差 × 1000，正值表示 SS 更优")
    ax.set_ylabel("客户编号")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax = axs[1, 1]
    ax.set_title(
        "每批最多延后一个请求的回报上限", loc="left", size=12, pad=12, weight="bold"
    )
    for i, (rule, name, color) in enumerate(
        [
            ("P", "P 准入", "#728bc7"),
            ("H", "KV 交接", "#dd9561"),
            ("either", "两者择一", "#3c436b"),
        ]
    ):
        gains = [
            1000
            * np.mean(
                [
                    float(r["gain"])
                    for r in interventions
                    if int(r["client"]) == c and r["rule"] == rule
                ]
            )
            for c in clients
        ]
        ax.barh(ys + (i - 1) * 0.26, gains, height=0.23, label=name, color=color)
    ax.set_yticks(ys, [str(c) for c in clients])
    ax.invert_yaxis()
    ax.set_xlabel("相对各自基线的回报差 × 1000，跨负载与 D 规则等权")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.text(
        0.04,
        0.026,
        "左下为长时对照。右下为独立的短轨迹枚举，事后选优包含未来信息。两组数值不可相加。计时来自开发版仿真模型。",
        size=10,
    )
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("experiment_logs/serving/policy_bench/servegen_v12"),
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    style()
    output = a.out or a.root / "summary.svg"
    example(a.root, output.with_name("same_gamma" + output.suffix))
    plot(a.root, output)
