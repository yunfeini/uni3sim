"""Paired metrics, stopping diagnostics and the cost of missed D decisions."""

from statistics import mean

import report_servegen_v20 as report
import workbook_servegen_v19 as prior

book, chart = prior.book, prior.previous
OUT = prior.OUT.with_name("servegen_v20.xlsx")
ROOT = report.root
SETS = {
    "holdout": "V17 回归",
    "fresh": "V18 回归",
    "new": "V19 回归",
    "teacher": "教师诊断",
}
METRICS = prior.METRICS
NAMES = {
    **book.NAMES,
    "fixed": "固定序号上限",
    "bound": "逐批上限",
    "first": "首次交换",
    "second": "第二次交换",
    "third": "第三次交换",
    "guard": "概率 ≥ 0.60",
    "renew": "V20 · 12 次完工",
    "live": "V20 · 每 10 秒",
}
LABELS = {
    **book.LABELS,
    "choice": "逐批选择",
    "offered": "有竞争批数",
    "total": "原序竞争数",
    "events": "决策数",
    "swaps": "交换数",
    "changed": "完工变化数",
    "window": "批编号",
    "ordinal": "竞争序号",
    "free": "空槽",
    "waiting": "等待数",
    "old": "原入选均值",
    "new": "候选均值",
    "confidence": "更短概率",
    "reached": "到达决策",
    "taken": "实际交换",
    "oracle": "上限选择",
    "marginal": "整档 Δ 回报",
    "utility": "效用",
    "steps": "梯度步数",
    "margin": "门槛",
    "warm": "预热",
    "rule": "规则号",
    "arrivals_s": "到达跨度 s",
    "busy_s": "整段历时 s",
    "peak": "峰值在途请求",
    "blocked": "KV 等待请求数",
    "n": "计分请求数",
    "p_wait_ms": "P 排队",
    "p_run_ms": "P 执行",
    "kv_wait_ms": "KV 等待",
    "link_wait_ms": "链路等待",
    "transfer_ms": "KV 传输",
    "d_wait_ms": "D 排队",
    "d_run_ms": "D 执行",
}
STAGES = tuple(s + "_ms" for s in report.audit.STAGES)


def read(path):
    return report.read(ROOT / path)


def units(r):
    return dict(
        r, **{m + "_ms": 1000 * float(r[m]) for m in ("e2e", "p99", "tpot", "ttft")}
    )


def paired(split):
    rows = [units(r) for r in read(split + "/cells.csv") if r["method"] != "learned"]
    if split != "teacher":
        for r in prior.rows(split):
            if r["method"] in ("V16-PG", "PA", "V18", "V19"):
                rows.append(
                    dict(r, method="V16-PG" if r["method"] == "PA" else r["method"])
                )
    return rows


def external():
    data = prior.external() + read("external.csv")
    return sorted(data, key=lambda r: (r["source"], r["load"] == "high", r["method"]))


def stress():
    return [
        units(r)
        for r in read("pressure/results.csv")
        + [v for v in read("pressure/renew.csv") if v["method"] == "renew"]
    ]


def summarize():
    for label, rows in [
        *((label, paired(split)) for split, label in SETS.items()),
        ("冻结外测", external()),
        ("连续压力", stress()),
    ]:
        for m in dict.fromkeys(r["method"] for r in rows):
            subset = [r for r in rows if r["method"] == m]
            yield dict(
                source=label,
                method=m,
                cells=len(subset),
                breaches=sum(r["safe"] != "True" for r in subset),
                **{k: mean(float(r[k]) for r in subset) for k in METRICS},
            )


def pages():
    yield (
        "汇总",
        "相对动态 UniBoost 的配对变化，先按负载计算再等权平均。延迟单位 ms。上限使用事后结果。",
        ("source", "method", "cells", "breaches", *METRICS),
        list(summarize()),
    )
    yield (
        "冻结外测",
        "预热 12 条，计分 24 条。每个来源的两档共用相同请求。",
        ("source", "load", "method", "safe", *METRICS),
        external(),
    )
    yield (
        "连续压力",
        "客户 158 使用 24 条独立预热，随后 512 条连续输入。低、高两档名义输出需求为 600、1050 token/s。",
        (
            "client",
            "level",
            "method",
            "n",
            "arrivals_s",
            "busy_s",
            "peak",
            "blocked",
            "events",
            "swaps",
            "safe",
            *METRICS,
            *STAGES,
        ),
        stress(),
    )
    for split, label in SETS.items():
        yield (
            label,
            "每档 72 条。V17 回归使用冻结策略原生执行，V18、V19 回归逐批回放匹配的原生分支。教师仅供诊断。",
            ("client", "level", "method", "safe", *METRICS),
            paired(split),
        )
    decisions = [
        dict(r, source=label)
        for split, label in SETS.items()
        for r in read(split + "/cells.csv")
        if r["method"] in ("V20", "fixed", "bound")
    ]
    yield (
        "逐批决策",
        "0 保持原序，1 至 3 表示在第几次竞争交换。统计各条件的决策和相对原序改变完工时间的请求数。",
        (
            "source",
            "client",
            "level",
            "method",
            "choice",
            "offered",
            "total",
            "events",
            "swaps",
            "changed",
            "gain",
        ),
        decisions,
    )
    yield (
        "阶段归因",
        "V20 相对 UniBoost 的请求平均阶段时间差，单位 ms。正值表示耗时增加。",
        ("source", "client", "level", *STAGES),
        [r for r in decisions if r["method"] == "V20"],
    )
    conflicts = [
        dict(r, source=label)
        for split, label in SETS.items()
        if (ROOT / split / "events.csv").exists()
        for r in read(split + "/events.csv")
    ]
    yield (
        "交换归因",
        "原序下每次交换相对不干预的效果。剩余长度为预计 token 数。单批 Δ 回报按 12 条计，整档仅替换这一批后按 72 条计。",
        (
            "source",
            "client",
            "level",
            "window",
            "ordinal",
            "free",
            "waiting",
            "old",
            "new",
            "confidence",
            "reached",
            "taken",
            "oracle",
            "changed",
            "gain",
            "marginal",
            "e2e_pct",
            "p99_pct",
            "out_tps_pct",
            *STAGES,
        ),
        conflicts,
    )
    yield (
        "留一选型",
        "6 个教师客户，24 个评分组。门槛在 guard 行为更短概率（1.1 表示始终保持原序），其余为模型分数阈值。",
        (
            "method",
            "source",
            "steps",
            "margin",
            "swaps",
            "gain",
            "utility",
            "breaches",
            "e2e_pct",
            "p99_pct",
            "out_tps_pct",
        ),
        [dict(r, method=r["kind"], source=r["context"]) for r in read("cv.csv")],
    )
    yield (
        "硬约束消融",
        "在每个训练折均要求所有组满足约束。0 始终保持原序。1 到 27 是概率、剩余排队数与尾部保护的组合。",
        (
            "client",
            "level",
            "warm",
            "rule",
            "swaps",
            "gain",
            "utility",
            "breaches",
            "e2e_pct",
            "p99_pct",
            "out_tps_pct",
        ),
        read("constrained_cv.csv"),
    )


def plot():
    plt = chart.plt
    font = chart.Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        chart.font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = chart.font_manager.FontProperties(
            fname=font
        ).get_name()
    navy = "#18334a"
    fig, ax = plt.subplots(figsize=(12, 10.2), facecolor="#f5f8fa")
    fig.subplots_adjust(left=0.225, right=0.97, top=0.85, bottom=0.092)
    fig.text(
        0.04,
        0.944,
        "V20   /   D 池交换能带来多少收益",
        fontsize=21,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.04,
        0.905,
        "相对动态 UniBoost 的配对变化。绿色表示改善，橙色表示退化。前两列为计分段内的实际决策与交换次数。",
        fontsize=10.8,
        color=navy,
    )
    records = []
    for split, label in list(SETS.items())[:3]:
        records.extend(
            (label + "   " + r["client"], r["level"], r)
            for r in read(split + "/cells.csv")
            if r["method"] == "V20"
        )
    records.extend(
        (NAMES[r["source"]], r["load"], r) for r in external() if r["method"] == "V20"
    )
    for m, label in (("live", "压力 · 10 秒"), ("renew", "压力 · 12 完工")):
        records.extend((label, r["level"], r) for r in stress() if r["method"] == m)
    ax.set_axis_off()
    ax.set_xlim(-0.5, 7.55)
    ax.set_ylim(len(records) - 0.5, -0.5)

    def label_text(x, y, title, weight="normal"):
        ax.text(
            x,
            y,
            title,
            ha="center",
            va="center",
            fontsize=9.7,
            color=navy,
            weight=weight,
        )

    for j, x in enumerate(
        ("决策", "交换", "Mean E2E", "P99", "TTFT", "TPOT", "输出 TPS", "约束")
    ):
        label_text(j, -1.28, x, "bold")
    for i, (label, load, r) in enumerate(records):
        if i % 2 == 0:
            ax.text(
                -1.04,
                i + 0.5,
                label,
                ha="right",
                va="center",
                fontsize=10,
                weight="bold",
                color=navy,
            )
        label_text(-0.72, i, NAMES[load])
        for j, k in enumerate(("events", "swaps", *book.SG, "safe")):
            if k == "safe":
                bg, title = (
                    ("#eef3f5", "通过") if r[k] == "True" else ("#ffb798", "越界")
                )
            elif j < 2:
                bg, title = ("#d8e6f4" if int(r[k]) else "#edf2f6"), r[k]
            else:
                v = float(r[k])
                title = f"{v:+.2f}%" if abs(v) >= 0.005 else "≈0"
                bg = (
                    "white"
                    if abs(v) < 0.005
                    else ("#a5dfd0" if (v > 0) == (k == "out_tps_pct") else "#ffd2b3")
                )
            ax.add_patch(
                chart.Rectangle((j - 0.49, i - 0.47), 0.98, 0.94, facecolor=bg)
            )
            label_text(j, i, title)
        if i % 2:
            ax.plot([-0.5, 7.5], [i + 0.5, i + 0.5], lw=0.6, c="#adbece")
    fig.text(
        0.036,
        0.046,
        "P99 增幅超过 1% 或吞吐降幅超过 1% 计越界。ServeGen 回归每档 72 条，外测 24 条，压力测试 512 条。",
        fontsize=10,
        color=navy,
    )
    fig.text(
        0.036,
        0.021,
        "压力测试在同一负载下比较两种预算。每 10 秒允许一次交换，或在同一窗口内每收到 12 个完工反馈再恢复一次。",
        fontsize=9.5,
        color=navy,
    )
    fig.savefig(OUT.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    book.write_tables(OUT, pages(), NAMES, LABELS)
    plot()
