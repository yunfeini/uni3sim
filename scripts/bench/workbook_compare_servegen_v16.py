"""Create the filterable workbook from audited comparison CSVs."""

import csv
from pathlib import Path

import xlsxwriter

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experiment_logs/serving/policy_bench/servegen_v16/comparison"
OUT = REPO / "docs/assets/servegen_v16_comparison.xlsx"
LABELS = {
    "suite": "实验",
    "scenario": "部署",
    "source": "来源",
    "slice": "起点或时间戳",
    "queues": "队列",
    "load": "负载",
    "scale": "强度系数",
    "method": "算法",
    "baseline": "对照",
    "n": "请求数",
    "e2e_ms": "平均 E2E",
    "p99_ms": "P99",
    "out_tps": "输出 TPS",
    "ttft_ms": "TTFT",
    "tpot_ms": "TPOT",
    "reward": "回报",
    "preemptions": "抢占",
    "group": "分组",
    "count": "条件数",
    "delta_reward": "Δ 回报",
    "wins": "胜",
    "losses": "负",
    "ties": "平",
    "breaches": "越界数",
    "breach": "越界",
    "client": "客户",
    "pool": "池",
    "window": "更新窗口",
    "t": "时刻 (s)",
    "samples": "样本",
    "pooled": "累计样本",
    "eligible": "可更新",
    "gamma": "γ",
    "changed": "有变化",
}
TEXT = {
    "suite",
    "scenario",
    "source",
    "load",
    "group",
    "method",
    "baseline",
    "pool",
    "slice",
}
NUMERIC = {
    "e2e_ms",
    "p99_ms",
    "out_tps",
    "ttft_ms",
    "tpot_ms",
    "gamma",
    "reward",
    "delta_reward",
}
NAMES = {
    "External": "短窗外测",
    "ServeGen": "ServeGen 长流",
    "Warm": "预热外测",
    "pd_disagg": "分离",
    "colocated": "共置",
    "low": "低",
    "high": "高",
    "burstgpt2_full": "BurstGPT2",
    "burstgpt3_full": "BurstGPT3",
    "azure_full": "Azure",
    "all": "总体",
    "UB": "UniBoost",
}
PAGES = [
    (
        "主要结果",
        "summary",
        "同一请求流先与各对照配对，表中为各条件百分比变化的等权均值。绿色表示改善，橙色表示回退。",
    ),
    (
        "各负载绝对值",
        "means",
        "延迟均为毫秒，吞吐为输出 token/s。每一行取各条件绝对值的平均，P99 在各条件内部计算。",
    ),
    (
        "分组对比",
        "summary",
        "分组互相重叠，请按分组筛选。胜平负按综合回报计算，越界指 P99 增加超过 1% 或吞吐下降超过 1%。",
    ),
    (
        "分组绝对值",
        "means",
        "按分组筛选可对照各来源、队列和负载。Q2 增加一整套副本。长流吞吐仅计批内活跃时段。",
    ),
    (
        "逐条件对比",
        "paired",
        "相对变化为当前算法除以对照再减一。延迟越低越好，吞吐越高越好。越界为 1 表示违反至少一项约束。",
    ),
    (
        "逐条件绝对值",
        "cells",
        "仅供模拟开发对比。短窗与预热外测的计分请求有重叠，请分开查看。短窗 UniBoost 的 γ 固定在初值 0.1。",
    ),
    (
        "长流更新",
        "gamma",
        "UniBoost 每 10 秒结算一个窗口。累计样本取最近 12 窗，γ 达上限后可能不再变化。",
    ),
    (
        "外测预热",
        "warm_gamma",
        "分离 Q1 的补充对照。每 10 秒注入一条历史请求，12 窗后在第 1500 条起的 24 条请求上计分。",
    ),
]


def workbook():
    with xlsxwriter.Workbook(OUT) as book:

        def fmt(**kw):
            return book.add_format(
                {
                    "font_name": "Microsoft YaHei",
                    "font_size": 10,
                    "valign": "vcenter",
                    **kw,
                }
            )

        title = fmt(
            bg_color="#153552", font_color="#FFFFFF", font_size=14, bold=True, indent=1
        )
        hint = fmt(bg_color="#E7F1F5", font_color="#23536C", indent=1)
        header = fmt(bg_color="#196374", font_color="white", bold=True)
        good = book.add_format({"bg_color": "#D7F2E6", "font_color": "#125D45"})
        bad = book.add_format({"bg_color": "#FFEADA", "font_color": "#994011"})
        styles = {}
        for index, (page, file, note) in enumerate(PAGES):
            with (ROOT / (file + ".csv")).open() as f:
                rows = list(csv.DictReader(f))
            if index < 2:
                rows = [
                    r
                    for r in rows
                    if r["group"] in (["all"] if index == 0 else ["high", "low"])
                ]
            if file in ("summary", "means"):
                rows.sort(
                    key=lambda r: (
                        ["ServeGen", "External", "Warm"].index(r["suite"]),
                        r["scenario"] != "pd_disagg",
                        r["group"],
                        r["method"] in ("FCFS", "SJF", "UniBoost"),
                    )
                )
            sheet = book.add_worksheet(page)
            sheet.hide_gridlines(2)
            sheet.set_zoom(85)
            sheet.set_tab_color("#1C7680" if index < 2 else "#547E99")
            sheet.set_default_row(21)
            fields = list(rows[0])
            end = len(fields) - 1
            sheet.merge_range(
                0,
                0,
                0,
                end,
                "UNI3SIM     /     "
                + page
                + "      ·      PD 分离 V16-PG     /     共置 V10-Joint",
                title,
            )
            sheet.merge_range(1, 0, 1, end, note, hint)
            sheet.set_row(0, 36)
            sheet.set_row(1, 30)
            sheet.set_row(2, 27)
            sheet.freeze_panes(3, 3)
            sheet.autofilter(2, 0, len(rows) + 2, end)
            for c, k in enumerate(fields):
                pct = k.endswith("_pct")
                label = LABELS[k.removesuffix("_pct")]
                sheet.write(2, c, ("Δ " if pct else "") + label, header)
                width = {
                    "group": 25,
                    "source": 17,
                    "slice": 21,
                    "suite": 20,
                    "method": 16,
                    "baseline": 15,
                }.get(k, 16 if pct or k in NUMERIC else 13)
                sheet.set_column(c, c, width)
                if pct or k == "delta_reward":
                    for op, format_ in [(">", good), ("<", bad)]:
                        threshold = 1e-8 if k == "delta_reward" else 0.000005
                        positive = (op == ">") == (k in ("delta_reward", "out_tps_pct"))
                        sheet.conditional_format(
                            3,
                            c,
                            len(rows) + 2,
                            c,
                            {
                                "type": "cell",
                                "criteria": ">" if positive else "<",
                                "value": threshold if positive else -threshold,
                                "format": format_,
                            },
                        )
                for i, r in enumerate(rows):
                    val = r[k]
                    if k in TEXT:
                        val = "/".join(NAMES.get(s, s) for s in val.split("/"))
                        form = "General"
                    else:
                        val = float(val) / (100 if pct else 1)
                        form = (
                            "+0.000%;-0.000%;0.000%"
                            if pct
                            else "0.000000"
                            if k in ("delta_reward", "reward")
                            else "0.000"
                            if k in NUMERIC
                            else "General"
                        )
                    key = (i % 2, form)
                    if key not in styles:
                        styles[key] = fmt(
                            bg_color=("#F0F6FA" if i % 2 else "#FFFFFF"),
                            num_format=form,
                            align="center",
                            font_color="#18354B",
                        )
                    sheet.write(i + 3, c, val, styles[key])
            sheet.set_landscape()
            sheet.fit_to_pages(1, 0)
            sheet.repeat_rows(0, 2)
    print(OUT)


if __name__ == "__main__":
    workbook()
