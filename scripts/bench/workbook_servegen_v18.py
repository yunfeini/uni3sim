"""Generate a paired metric workbook and two PD action maps."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import workbook_servegen_v17 as book
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT = book.ROOT.with_name("servegen_v18")
OUT = book.OUT.with_name("servegen_v18.xlsx")
NAMES = {
    **book.NAMES,
    "early_profile": "前半程 · 按客户",
    "early_load": "前半程 · 按负载",
    "late_oracle": "后半程 · 事后上限",
    "known_load": "给定负载",
    "pgR": "V16-PG + D置信门",
    "prior": "V18 共用先验",
    "history96": "V18 来源历史",
    **{
        name + "_" + level: label + suffix
        for name, label in (
            ("old", "5 策略"),
            ("order", "8 策略"),
            ("full", "9 策略"),
            ("union", "11 策略"),
            ("v17", "V17 原 7 策略"),
        )
        for level, suffix in (("load", " · 按负载上限"), ("profile", " · 按客户上限"))
    },
}
GROUPS = {
    "fresh": "新增客户",
    "holdout": "V17 回归",
    "validation": "V16 回归",
    "teacher": "教师",
}
MENU = ("UB", "AA", "AS", "US", "SA", "SS", "pg", "pgSS", "pgR")


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def cells(split):
    result = read(split + "/cells.csv")
    for row in result:
        for k in ("e2e", "p99", "ttft", "tpot"):
            row[k + "_ms"] = 1000 * float(row[k])
    return result


def pages():
    warm = read("external.csv")
    for r in warm:
        for k in book.SG:
            r[k] = r[k.replace("_pct", "_ms_pct")] if k != "out_tps_pct" else r[k]
    metrics = (*book.COMMON, *book.SG, "gain")
    summary = []
    for split, label in GROUPS.items():
        for row in read(split + "/summary.csv"):
            if split in ("fresh", "validation") and row["method"] not in (
                "V18",
                "UB",
                "SA",
                "pg",
            ):
                continue
            for k in ("e2e", "p99", "ttft", "tpot"):
                row[k + "_ms"] = 1000 * float(row[k])
            summary.append(dict(row, source=label, cells=row["n"]))
    for m in ("UniBoost", "pg", "prior", "history96"):
        rows = [r for r in warm if r["method"] == m]
        summary.append(
            dict(
                source="外测",
                method=m,
                cells=len(rows),
                breaches=sum(r["safe"] == "False" for r in rows),
                **{k: mean(float(r[k]) for r in rows) for k in metrics},
            )
        )
    yield (
        "配对汇总",
        "PD 分离 Q1。延迟用 ms。先相对 UniBoost 算变化，再按条件等权平均。客户上限和负载上限使用完工标签。教师汇总限六位九策略客户。",
        ("source", "method", "cells", "breaches", *metrics),
        summary,
    )
    yield (
        "预热外测",
        "同一请求流先预热 12 条，再计分 24 条。来源历史来自预热前的 96 条，限推理时使用。",
        ("source", "load", "method", "choice", "safe", *metrics),
        warm,
    )
    for split, label in GROUPS.items():
        yield (
            label,
            "按客户和强度配对，延迟用 ms。越界指 P99 增幅超过 1% 或活跃输出 TPS 降幅超过 1%。事后上限只用于诊断。",
            ("client", "level", "method", "choice", "safe", *metrics),
            cells(split),
        )
    for split in ("teacher", "holdout"):
        yield (
            GROUPS[split] + "交互",
            "P 收益反转表示切换 D 排序改变了缩批收益符号。D 收益反转表示缩批改变了切换 D 排序的收益符号。",
            (
                "client",
                "level",
                "admit_arrival",
                "admit_short",
                "reverse",
                "decode_normal",
                "decode_pg",
                "decode_reverse",
                "interaction",
                "oracle",
            ),
            read(split + "/interactions.csv"),
        )

    yield (
        "给定负载",
        "仅供诊断。教师留一客户和 V17 回归都按已知真实强度预测，未部署在线切换。",
        ("source", "client", "level", "choice", "safe", *book.SG, "gain"),
        [
            dict(r, source=label)
            for path, label in (
                ("known_load.csv", "教师留一"),
                ("holdout/known_load.csv", "V17 回归"),
            )
            for r in read(path)
        ],
    )
    yield (
        "前后半程",
        "每档按后 3 批重算指标。前半程使用此前各策略轨迹选优，后半程使用各自完整历史，无法推断实际切换成本。",
        ("source", "client", "level", "method", "choice", "safe", *book.SG, "gain"),
        [dict(r, source=GROUPS[r["split"]]) for r in read("prefix.csv")],
    )


def plot():
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    fig = plt.figure(figsize=(13, 11), facecolor="#f6f8fa")
    navy = "#152f49"
    fig.text(
        0.035,
        0.95,
        "同一组联合动作，在哪些请求分布上有收益？",
        fontsize=21,
        color=navy,
        weight="bold",
    )
    fig.text(
        0.035,
        0.911,
        "相对动态 UniBoost 的综合回报差 × 1000     /     绿色为改善，橙色为下降，灰色 × 表示越界，边框标出每行可行最优",
        color="#385770",
        fontsize=11,
    )
    for split, top, height in (("teacher", 0.835, 0.405), ("holdout", 0.334, 0.27)):
        ax = fig.add_axes([0.137, top - height, 0.83, height])
        ax.set_axis_off()
        grid = {}
        for r in cells(split):
            if r["method"] in MENU:
                grid.setdefault((r["client"], r["level"]), {})[r["method"]] = r
        grid = {key: v for key, v in grid.items() if len(v) == len(MENU)}
        ax.set_xlim(-0.5, len(MENU) - 0.5)
        ax.set_ylim(len(grid) - 0.5, -0.5)
        for i, (key, rows) in enumerate(grid.items()):
            best = max(
                (m for m in MENU if rows[m]["safe"] == "True"),
                key=lambda m: float(rows[m]["gain"]),
            )
            ax.text(
                -0.66,
                i,
                key[0] + "   " + book.NAMES[key[1]],
                ha="right",
                va="center",
                color=navy,
                fontsize=11,
            )
            for j, m in enumerate(MENU):
                if not i:
                    ax.text(
                        j,
                        -0.94,
                        m,
                        ha="center",
                        va="center",
                        weight="bold",
                        color=navy,
                        fontsize=11,
                    )
                r = rows[m]
                gain = float(r["gain"]) * 1000
                safe = r["safe"] == "True"
                color = (
                    "#e4e8ec"
                    if not safe
                    else "#fff"
                    if abs(gain) < 0.05
                    else "#a0dfcb"
                    if gain > 0
                    else "#ffd1ab"
                )
                ax.add_patch(
                    Rectangle(
                        (j - 0.487, i - 0.465),
                        0.974,
                        0.93,
                        facecolor=color,
                        edgecolor=navy if m == best else "none",
                        lw=1.5,
                    )
                )
                label = f"{gain:+.1f}" if abs(gain) >= 0.05 else "0"
                ax.text(
                    j,
                    i,
                    ("" if safe else "× ") + label,
                    ha="center",
                    va="center",
                    color=navy if safe else "#697887",
                    fontsize=10,
                )
        fig.text(
            0.04, top + 0.023, GROUPS[split], color=navy, fontsize=11, weight="bold"
        )
    fig.text(
        0.04,
        0.022,
        "每行独立计算 P99 和活跃输出 TPS。越界阈值分别为 +1% 和 −1%。每个教师条件 60 条请求，回归条件 72 条。开发仿真。",
        fontsize=10,
        color="#405c76",
    )
    fig.savefig(OUT.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    book.write_tables(OUT, pages(), NAMES)
    plot()
