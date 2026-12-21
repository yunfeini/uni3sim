"""Paired intervention data, action envelopes and evaluation of frozen V21."""

from statistics import mean

import workbook_servegen_v20 as prev

book, chart = prev.book, prev.chart
OUT = prev.OUT.with_name("servegen_v21.xlsx")
ROOT = prev.ROOT.with_name("servegen_v21")
SETS = {"validation": "独立客户验证", "pressure": "连续压力", "teacher": "教师诊断"}
METRICS, STAGES = prev.METRICS, prev.STAGES
NAMES = {
    **prev.NAMES,
    "renew": "V20",
    "actor": "V21",
    "fixed": "逐档上限",
    "clear": "积压时禁止",
    "cap": "数量与年龄限制",
    "veto": "首次否决",
    "raw": "无风险扣分",
}
LABELS = {
    **prev.LABELS,
    "penalty": "风险系数",
    "intercept": "常数项减门槛",
    "pair": "候选对贡献",
    "handoff": "跨池及队列贡献",
    "distribution": "八高斯贡献",
    "kv_cost": "KV 扣分",
    "tail_cost": "尾延迟扣分",
    "tps_cost": "吞吐扣分",
    "raw": "扣分前",
    "net": "扣分后",
    "removed": "扣分改变动作",
    "pending": "有积压决策数",
    "denied": "否决次数",
    "now": "触发时刻 s",
    "oldest": "最长等待 ms",
    "backlog": "积压数",
    "copying": "传输中",
    "prefill": "P 未完成",
    "prompt": "P 输入总长",
    "reference": "原交换数",
    "choice": "批次动作",
    **{k: "Δ " + prev.LABELS[k] + " ms" for k in STAGES},
}


def read(path):
    return book.read(ROOT / path)


def cells(split, filename="cells"):
    return sorted(
        [prev.units(r) for r in read(f"{split}/{filename}.csv")],
        key=lambda r: (int(r["client"]), r["level"] == "high"),
    )


def external():
    return sorted(
        prev.external() + read("external.csv"),
        key=lambda r: (r["source"], r["load"] == "high", r["method"]),
    )


def comparisons():
    for label, rows in [
        *(
            (label, cells(split) + cells(split, "bounds"))
            for split, label in SETS.items()
        ),
        ("冻结外测", external()),
    ]:
        for m in dict.fromkeys(r["method"] for r in rows):
            sub = [r for r in rows if r["method"] == m]
            yield dict(
                source=label,
                method=m,
                cells=len(sub),
                breaches=sum(r["safe"] != "True" for r in sub),
                **{k: mean(float(r[k]) for r in sub) for k in METRICS},
            )


def pages():
    yield (
        "汇总",
        "相对动态 UniBoost，先按条件配对再等权平均。延迟单位 ms。上限限于五种预设规则，未加入 V21。",
        ("source", "method", "cells", "breaches", *METRICS),
        list(comparisons()),
    )
    yield (
        "冻结外测",
        "各档 12 条预热与 24 条计分，同一来源两档共用请求。延迟单位 ms。",
        ("source", "load", "method", "safe", *METRICS),
        external(),
    )
    yield (
        "实际决策分解",
        "仅限实际到达的状态。前三组特征对线性分数的贡献与常数相加得到扣分前分数，扣分后大于 0 则交换。",
        (
            "source",
            "level",
            "window",
            "now",
            "backlog",
            "intercept",
            "pair",
            "handoff",
            "distribution",
            "raw",
            "kv_cost",
            "tail_cost",
            "tps_cost",
            "net",
            "removed",
            "swaps",
        ),
        read("scores.csv"),
    )
    for split, label in SETS.items():
        yield (
            label,
            "客户 158 每档 512 条，其余客户每档合并四批共 144 条。延迟及各阶段差值单位 ms。积压指 P 已结束但 D 尚未接收。",
            (
                "client",
                "level",
                "method",
                "n",
                "events",
                "pending",
                "denied",
                "swaps",
                "blocked",
                "safe",
                *METRICS,
                *STAGES,
            ),
            cells(split),
        )
    yield (
        "五规则上限",
        "每档选择单一规则或逐批选择。U 原生，R V20，C 积压时禁止，K 数量与年龄限制，V 首次否决。",
        ("source", "client", "level", "method", "choice", *METRICS),
        [
            dict(
                r,
                source=label,
                choice=" ".join(
                    {"UB": "U", "renew": "R", "clear": "C", "cap": "K", "veto": "V"}[k]
                    for k in r["choice"].split()
                ),
            )
            for split, label in SETS.items()
            for r in cells(split, "bounds")
        ],
    )
    yield (
        "首次否决归因",
        "每个发生否决的批次对比未否决的 V20。两分支在否决前一致，之后各自决策。阶段差值按整批请求平均。",
        (
            "source",
            "client",
            "level",
            "window",
            "now",
            "backlog",
            "oldest",
            "copying",
            "prefill",
            "prompt",
            "reference",
            "swaps",
            "changed",
            "gain",
            *book.SG,
            *STAGES,
        ),
        [
            dict(
                r, source=label, backlog=r["pending"], oldest=1000 * float(r["oldest"])
            )
            for split, label in SETS.items()
            for r in read(split + "/veto.csv")
        ],
    )
    yield (
        "旧地图回放",
        "每档六批，每批 12 条。0 保持原序，1 至 3 为选择交换的竞争序号。教师为样本内结果。",
        (
            "source",
            "client",
            "level",
            "method",
            "choice",
            "swaps",
            "gain",
            "utility",
            "breaches",
            "e2e_pct",
            "p99_pct",
            "out_tps_pct",
        ),
        [
            dict(r, source=label)
            for split, label in prev.SETS.items()
            for r in read(split + "_paired.csv")
        ],
    )
    yield (
        "留一选型",
        "只使用六位 ServeGen 教师客户，共 24 个评分组。每个配置逐客户留出并重新训练，按照平均带罚效用选型。",
        (
            "source",
            "steps",
            "margin",
            "penalty",
            "swaps",
            "gain",
            "utility",
            "breaches",
            "e2e_pct",
            "p99_pct",
            "out_tps_pct",
        ),
        [dict(r, source=r["context"]) for r in read("cv.csv")],
    )


def plot():
    plt = chart.plt
    font = chart.Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        chart.font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = chart.font_manager.FontProperties(
            fname=font
        ).get_name()
    navy = "#15324a"
    fig = plt.figure(figsize=(12, 8.4), facecolor="#f6f9fb")
    fig.text(
        0.046,
        0.931,
        "V21    /    跨池反馈对延迟与吞吐的影响",
        size=22,
        color=navy,
        weight="bold",
    )
    fig.text(
        0.046,
        0.886,
        "上图分解相对 UniBoost 的平均等待变化。下表按条件对比冻结 V21 与动态 UniBoost，绿色为改善，橙色为退化。",
        size=11,
        color=navy,
    )
    stress = cells("pressure")
    for j, load in enumerate(("low", "high")):
        ax = fig.add_axes([0.1 + j * 0.49, 0.65, 0.335, 0.155], facecolor="#f6f9fb")
        rows = [
            r
            for r in stress
            if r["level"] == load and r["method"] in ("renew", "actor")
        ]
        ax.set_title(
            ("低负载    600" if not j else "高负载    1050") + " token/s",
            loc="left",
            size=12,
            color=navy,
        )
        for i, (key, label, color) in enumerate(
            [("kv_wait_ms", "KV 等待", "#116c7e"), ("d_wait_ms", "D 排队", "#a2601a")]
        ):
            for a, r in enumerate(rows):
                value = float(r[key])
                y = a + (i - 0.5) * 0.36
                ax.barh(y, value, height=0.3, color=color)
                ax.text(
                    value + (0.02 if value >= 0 else -0.02),
                    y,
                    f"{value:+.3f}",
                    va="center",
                    ha="left" if value >= 0 else "right",
                    size=10,
                    color=color,
                )
        ax.axvline(0, c=navy, lw=0.7)
        ax.set(
            yticks=[0, 1],
            yticklabels=["V20", "V21"],
            xticks=[],
            xlim=(-0.67, 0.8),
            ylim=(1.55, -0.55),
        )
        ax.tick_params(length=0, labelcolor=navy)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.32, 0.61, "■   KV 交接等待  (ms)", color="#116c7e", size=11)
    fig.text(0.53, 0.61, "■   D 池排队  (ms)", color="#a2601a", size=11)
    ax = fig.add_axes([0.045, 0.091, 0.91, 0.475])
    records = [
        (f"验证  {r['client']}", r["level"], r)
        for r in cells("validation")
        if r["method"] == "actor"
    ]
    records.extend(
        ("压力  158", r["level"], r) for r in stress if r["method"] == "actor"
    )
    records.extend(
        (NAMES[r["source"]], r["load"], r) for r in external() if r["method"] == "V21"
    )
    ax.axis("off")
    ax.set(xlim=(-1.7, 7.55), ylim=(len(records) - 0.5, -1.65))

    def label(x, y, title, weight="normal"):
        ax.text(
            x,
            y,
            title,
            ha="center",
            va="center",
            fontsize=10,
            color=navy,
            weight=weight,
        )

    for j, v in enumerate(
        ("负载", "决策 / 交换", "平均 E2E", "P99", "TTFT", "TPOT", "输出 TPS", "约束")
    ):
        label(j, -1, v, "bold")
    for i, (name, load, r) in enumerate(records):
        if i % 2 == 0:
            label(-1, i + 0.5, name, "bold")
        label(0, i, NAMES[load])
        label(1, i, r["events"] + " / " + r["swaps"])
        for j, k in enumerate((*book.SG, "safe"), 2):
            if k == "safe":
                bg, title = (
                    ("#e1edf4", "通过") if r[k] == "True" else ("#ffb89b", "越界")
                )
            else:
                v = float(r[k])
                title = f"{v:+.3f}%" if abs(v) >= 0.0005 else "≈0"
                bg = (
                    "white"
                    if abs(v) < 0.0005
                    else ("#a9e3d6" if (v > 0) == (k == "out_tps_pct") else "#ffd4bc")
                )
            ax.add_patch(
                chart.Rectangle((j - 0.49, i - 0.46), 0.98, 0.92, facecolor=bg)
            )
            label(j, i, title)
        if i % 2:
            ax.plot([-1.62, 7.5], [i + 0.5, i + 0.5], c="#bdccd5", lw=0.55)
    fig.text(
        0.05,
        0.039,
        "每档计分请求数为验证 144、压力 512、外测 24。P99 增幅超过 1% 或吞吐降幅超过 1% 计越界。",
        color=navy,
        size=10,
    )
    fig.savefig(OUT.with_suffix(".png"), dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    book.write_tables(OUT, pages(), NAMES, LABELS)
    plot()
