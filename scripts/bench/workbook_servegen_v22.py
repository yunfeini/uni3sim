"""Numerical V22 results, including paired external controls and option ceilings."""

import json
from statistics import mean

import workbook_servegen_v21 as prev

book, chart = prev.book, prev.chart
OUT = prev.OUT.with_name("servegen_v22.xlsx")
ROOT = prev.ROOT.with_name("servegen_v22")
SETS = {
    "unseen": "新增客户",
    "validation": "已有验证",
    "pressure": "短压力",
    "long": "连续跨窗",
}
REG = {"teacher": "教师", "holdout": "V17 回归", "fresh": "V18 回归", "new": "V19 回归"}
METRICS = prev.METRICS
NAMES = {
    **prev.NAMES,
    "customer": "客户独立历史",
    "shared": "共享先验",
    "rolling": "滚动八高斯",
    "Roll": "V21 滚动",
    "V22": "V22 五选项",
    "V22b": "V22b 六选项",
    "six": "六选项回放",
    "none": "无竞争",
    "renew": "V20 原规则",
    "fixed5": "五选项逐档上限",
    "fixed6": "六选项逐档上限",
    "bound5": "五选项逐批上限",
    "bound6": "六选项逐批上限",
    "long": "连续",
    "profile": "仅分布",
    "queue": "仅队列及竞争",
    "joint": "分布与队列",
}
LABELS = {
    **prev.LABELS,
    "history": "历史样本数",
    "shared_q99": "共享 log P99",
    "shared_net": "共享净分数",
    "delta_score": "分数变动",
    "shared_action": "共享交换",
    "rank": "延迟降序排名",
    "base_rank": "原排名",
    "weight": "P99 线性权重",
    "baseline": "请求标识",
    "base_ms": "原 E2E ms",
    "kv_abs": "KV 等待 ms",
    "d_abs": "D 排队 ms",
    "finish_ms": "完工时刻 ms",
    "q50": "输出 log P50",
    "q99": "输出 log P99",
    "active": "选主动规则批数",
    "elapsed": "时长 s",
    "arrivals": "到达请求",
    "carry": "期初未完工",
    "pending": "期初待交接",
    "finished": "完工请求",
    "tokens": "完工输出 token",
    "choice": "上层选择",
}


def read(path):
    return book.read(ROOT / path)


def cells(s):
    return sorted(
        [prev.prev.units(r) for r in read(s + "/cells.csv")],
        key=lambda r: (int(r["client"]), r["level"] == "high"),
    )


def external():
    data = [r for r in prev.external() if r["method"] in ("UniBoost", "V20", "V21")]
    data += (
        read("baselines.csv")
        + read("external.csv")
        + read("rolling/external.csv")
        + read("extended/external.csv")
    )
    methods = ("UniBoost", "FCFS", "SJF", "SRPT", "V20", "V21", "Roll", "V22", "V22b")
    if len(data) != 54:
        raise ValueError("external comparison incomplete")
    keys = {(r["source"], r["load"], r["method"]) for r in data}
    if len(keys) != len(data):
        raise ValueError("duplicate external result")
    for r in data:
        (ub,) = [
            b
            for b in data
            if b["source"] == r["source"]
            and b["load"] == r["load"]
            and b["method"] == "UniBoost"
        ]
        for k in book.COMMON:
            value = 100 * (float(r[k]) / float(ub[k]) - 1)
            if abs(value - float(r[k.removesuffix("_ms") + "_pct"])) > 1e-7:
                raise ValueError("external control mismatch")
    return sorted(
        data,
        key=lambda r: (r["source"], r["load"] == "high", methods.index(r["method"])),
    )


def summarize():
    for label, rows in [
        ("冻结外测", external()),
        *((label, cells(s)) for s, label in SETS.items()),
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


def tails():
    """Report the union of the three slowest requests, following IDs across runs."""
    for s in ("validation", "unseen"):
        records = cells(s)
        for c in sorted({v["client"] for v in records}):
            bank = {}
            for m in ("UB", "Roll", "V22", "V22b"):
                folder, key = (
                    (prev.ROOT, "base")
                    if s == "validation" and m == "UB"
                    else (ROOT, m)
                )
                ds = "sg_feedback_" + c
                path = (
                    folder
                    / s
                    / key
                    / "pd_disagg"
                    / ds
                    / "results"
                    / f"{ds}_s1_{key}.json"
                )
                raw = json.loads(path.read_text())
                bank[m] = raw["scheduler_runtime"]["prefill-0"]["scheduling_policy"][
                    "pd_paths"
                ]
            levels = json.loads(
                (
                    (prev.ROOT if s == "validation" else ROOT) / s / "inputs.json"
                ).read_text()
            )[c]["levels"]
            for level in ("low", "high"):
                ranked = {}
                ids = set()
                for m, paths in bank.items():
                    group = sorted(
                        [r for r in paths if levels[int(r["arrival"] // 10)] == level],
                        key=lambda r: -r["e2e"],
                    )
                    if len(group) != 144:
                        raise ValueError("tail size mismatch")
                    ranked[m] = {
                        r["request_id"]: (j, r) for j, r in enumerate(group, 1)
                    }
                    ids.update(r["request_id"] for r in group[:3])
                    p99 = 1000 * (0.57 * group[1]["e2e"] + 0.43 * group[2]["e2e"])
                    expected = next(
                        r["p99_ms"]
                        for r in records
                        if r["client"] == c and r["method"] == m and r["level"] == level
                    )
                    if abs(p99 - expected) > 1e-7:
                        raise ValueError("tail contribution mismatch")
                for rid in sorted(ids, key=lambda rid: ranked["UB"][rid][0]):
                    base_rank, base = ranked["UB"][rid]
                    for m, group in ranked.items():
                        rank, r = group[rid]
                        yield dict(
                            client=c,
                            level=level,
                            method=m,
                            baseline=rid,
                            rank=rank,
                            base_rank=base_rank,
                            weight={2: 0.57, 3: 0.43}.get(rank, 0),
                            base_ms=base["e2e"] * 1000,
                            e2e_ms=r["e2e"] * 1000,
                            kv_abs=r["kv_wait"] * 1000,
                            d_abs=r["d_wait"] * 1000,
                            finish_ms=r["finish"] * 1000,
                            **{
                                stage: 1000 * (r[stage[:-3]] - base[stage[:-3]])
                                for stage in prev.STAGES
                            },
                        )


def pages():
    yield (
        "概要",
        "按条件等权汇总，变化均相对同输入动态 UniBoost，绝对时延单位 ms。V21 在外测使用共享先验，在 ServeGen 使用客户独立历史。",
        ("source", "method", "cells", "breaches", *METRICS),
        list(summarize()),
    )
    yield (
        "冻结外测",
        "每档 12 条预热、24 条计分，共用偏移 1500。SJF 和 SRPT 使用在线预测。FCFS 原生日志未提供抢占计数。",
        ("source", "load", "method", "safe", *METRICS),
        external(),
    )
    yield (
        "外测决策",
        "八高斯仅使用此前已完成的 12 条预热请求。无竞争表示调度未到达可交换事件。",
        (
            "source",
            "load",
            "method",
            "history",
            "choice",
            "events",
            "swaps",
            "q50",
            "q99",
        ),
        read("external_routes.csv"),
    )
    yield (
        "外测历史对照",
        "V21 在相同决策点仅替换历史，净分数大于零才交换。P99 列为八高斯估计的输出长度对数分位数。",
        (
            "source",
            "load",
            "now",
            "backlog",
            "shared_q99",
            "q99",
            "shared_net",
            "net",
            "delta_score",
            "shared_action",
            "swaps",
        ),
        read("external_margins.csv"),
    )
    for split, label in SETS.items():
        yield (
            label,
            "相对 UniBoost。每个条件的阶段差按请求平均。P99 增幅超过 1% 或输出 TPS 降幅超过 1% 计越界。",
            (
                "client",
                "level",
                "method",
                "n",
                "events",
                "swaps",
                "safe",
                *METRICS,
                *prev.STAGES,
            ),
            cells(split),
        )
    yield (
        "尾部请求追踪",
        "按请求 ID 匹配各策略最慢三条的并集。每档 144 条，P99 为第二慢的 57% 与第三慢的 43% 之和。阶段差均相对原序。",
        (
            "client",
            "level",
            "baseline",
            "method",
            "base_rank",
            "rank",
            "weight",
            "base_ms",
            "e2e_ms",
            "kv_abs",
            "d_abs",
            "finish_ms",
            *prev.STAGES,
        ),
        list(tails()),
    )
    yield (
        "跨窗积压",
        "第 24 窗从 240 s 开始。期初未完工包括全部已到达且尚未完工的请求。末窗包括排空。",
        (
            "method",
            "window",
            "elapsed",
            "arrivals",
            "finished",
            "tokens",
            "carry",
            "pending",
            "events",
            "swaps",
            "choice",
            "history",
        ),
        read("long/windows.csv"),
    )
    yield (
        "逐窗决策",
        "仅展示发生竞争的窗口。历史为此前窗口 D 侧完工样本，少于 8 条使用共享先验。",
        (
            "source",
            "client",
            "level",
            "window",
            "method",
            "choice",
            "history",
            "backlog",
            "events",
            "swaps",
            "q50",
            "q99",
        ),
        [
            dict(
                r,
                source=label,
                backlog=r["pending"],
                choice="Roll" if r["method"] == "Roll" else r["choice"],
            )
            for s, label in SETS.items()
            for r in read(s + "/routes.csv")
        ],
    )
    yield (
        "候选策略上限",
        "0 原序，1 V20，2 无积压，3 数量及年龄，4 首次否决，5 滚动 V21。六选项为离线回放。逐批上限在 625 或 1296 种组合中按整档约束筛选。",
        ("source", "client", "level", "method", "choice", "safe", *METRICS),
        [
            prev.prev.units(dict(r, source=label))
            for s, label in (
                ("teacher", "教师"),
                ("validation", "已有验证"),
                ("unseen", "新增客户"),
            )
            for r in read(s + "/expanded.csv")
        ],
    )
    yield (
        "历史消融",
        "固定 V21 权重，三种历史下同一批的首次交换序号。0 表示未交换，教师一栏为样本内诊断。",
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
            for s, label in REG.items()
            for r in read(s + "_history.csv")
        ],
    )
    yield (
        "上层留一",
        "上层按 6 个客户留一，预先训练的 V20 下层固定。32 个条件，负回报与正回报均保留。",
        (
            "source",
            "steps",
            "margin",
            "active",
            "gain",
            "utility",
            "breaches",
            "e2e_pct",
            "p99_pct",
            "out_tps_pct",
        ),
        [dict(r, source=r["context"]) for r in read("cv.csv")],
    )
    yield (
        "五选项回放",
        "V17 至 V19 旧地图每档六批共 72 条。0 原序，1 V20，2 无积压，3 数量及年龄，4 首次否决。",
        (
            "source",
            "client",
            "level",
            "method",
            "choice",
            "gain",
            "utility",
            "breaches",
            "e2e_pct",
            "p99_pct",
            "out_tps_pct",
        ),
        [
            dict(r, source=label)
            for s, label in list(REG.items())[1:]
            for r in read(s + "_replay.csv")
        ],
    )


def plot():
    plt = chart.plt
    font = chart.Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        chart.font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = chart.font_manager.FontProperties(
            fname=font
        ).get_name()
    navy = "#172f46"
    fig = plt.figure(figsize=(12, 10.8), facecolor="#f5f8fa")
    fig.text(
        0.048,
        0.937,
        "V22    /    滚动八高斯与分层策略选择",
        size=21,
        color=navy,
        weight="bold",
    )
    fig.text(
        0.048,
        0.895,
        "同输入动态 UniBoost 为基准。绿色表示改善，橙色表示退化。吞吐越高越好，延迟越低越好。",
        size=11,
        color=navy,
    )

    def grid(ax, records):
        ax.axis("off")
        ax.set(xlim=(-2.35, 6.65), ylim=(len(records) - 0.5, -1.7))

        def label(x, y, text, weight="normal", align="center"):
            ax.text(
                x,
                y,
                text,
                ha=align,
                va="center",
                fontsize=10.4,
                color=navy,
                weight=weight,
            )

        for i, t in enumerate(
            ("平均 E2E", "P99", "TTFT", "TPOT", "输出 TPS", "Δ 回报", "越界")
        ):
            label(i, -1, t, "bold")
        for i, (name, r) in enumerate(records):
            label(-0.64, i, name, "normal", "right")
            for j, key in enumerate((*book.SG, "gain", "breaches")):
                if key == "breaches":
                    bg, title = (
                        ("#ffdec7" if r[key] else "#e3eef6"),
                        f"{r[key]}/{r['cells']}",
                    )
                else:
                    val = float(r[key])
                    small = abs(val) < (0.0000005 if key == "gain" else 0.0005)
                    bg = (
                        "white"
                        if small
                        else (
                            "#a8e1d3"
                            if (val > 0) == (key in ("out_tps_pct", "gain"))
                            else "#ffd6b8"
                        )
                    )
                    title = (
                        "≈0"
                        if small
                        else (f"{val:+.6f}" if key == "gain" else f"{val:+.3f}%")
                    )
                ax.add_patch(
                    chart.Rectangle((j - 0.49, i - 0.46), 0.98, 0.92, facecolor=bg)
                )
                label(j, i, title)

    rows = list(summarize())
    fig.text(
        0.048,
        0.837,
        "01   BurstGPT2、BurstGPT3 和 Azure    ·    六档冻结外测",
        size=13,
        color=navy,
        weight="bold",
    )
    grid(
        fig.add_axes([0.044, 0.55, 0.93, 0.27]),
        [
            (NAMES.get(r["method"], r["method"]), r)
            for r in rows
            if r["source"] == "冻结外测" and r["method"] != "UniBoost"
        ],
    )
    fig.text(
        0.048,
        0.49,
        "02   ServeGen    ·    按验证集及连续输入分别计分",
        size=13,
        color=navy,
        weight="bold",
    )
    grid(
        fig.add_axes([0.044, 0.115, 0.93, 0.355]),
        [
            (r["source"] + "  ·  " + NAMES[r["method"]], r)
            for r in rows
            if r["source"] != "冻结外测" and r["method"] in ("Roll", "V22", "V22b")
        ],
    )
    fig.text(
        0.05,
        0.065,
        "每档计分样本数为外测 24、两组验证各 144、短压力 512、连续跨窗 2,200。越界指 P99 增幅超过 1% 或输出 TPS 降幅超过 1%。",
        color=navy,
        size=10,
    )
    fig.text(
        0.05,
        0.035,
        "V21 滚动保留下层权重并更新历史。V22 的五个选项依赖原序和 V20，V22b 额外允许选择滚动 V21。",
        color=navy,
        size=10,
    )
    fig.savefig(OUT.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    book.write_tables(OUT, pages(), NAMES, LABELS)
    plot()
