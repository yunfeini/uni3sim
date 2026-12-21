"""Build numeric external summaries and the frozen V17 comparisons."""

import csv
from collections import defaultdict
from statistics import mean

import view_external_v16 as view
import xlsxwriter

ROOT = view.BASE.parent.parent / "servegen_v17"
OUT = view.OUT / "burstgpt_azure_v17.xlsx"
COMMON = ("e2e_ms", "p99_ms", "ttft_ms", "tpot_ms", "out_tps")
ALL = (
    "e2e_ms",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "ttft_ms",
    "ttft_p99_ms",
    "tpot_ms",
    "tpot_p99_ms",
    "out_tps",
    "req_s",
)
LABELS = {
    "source": "来源",
    "scenario": "部署",
    "method": "算法",
    "load": "负载",
    "queues": "副本",
    "slice": "窗口起点",
    "scale": "速率系数",
    "count": "条件数",
    "e2e_ms": "E2E 均值",
    "p50_ms": "E2E P50",
    "p95_ms": "E2E P95",
    "p99_ms": "E2E P99",
    "ttft_ms": "TTFT 均值",
    "ttft_p99_ms": "TTFT P99",
    "tpot_ms": "TPOT 均值",
    "tpot_p99_ms": "TPOT P99",
    "out_tps": "输出 TPS",
    "req_s": "请求 / s",
    "level": "强度",
    "client": "客户",
    "gain": "Δ 回报",
    "cells": "条件数",
    "acted": "干预次数",
    "breaches": "越界数",
    "choice": "运行策略",
    "safe": "约束通过",
    "baseline": "基线",
    "interaction": "交互项",
    "admit_arrival": "缩批收益 · D 到达",
    "admit_short": "缩批收益 · D 短优先",
    "reverse": "P 收益反转",
    "decode_reverse": "D 收益反转",
    "decode_normal": "D 收益 · 正常放行",
    "decode_pg": "D 收益 · 开启缩批",
    "oracle": "事后最优",
    "oracle_gain": "事后 Δ 回报",
}
NAMES = {
    **view.SOURCES,
    "pd_disagg": "PD 分离",
    "colocated": "PD 共置",
    "low": "低",
    "high": "高",
    "all": "全体",
    "True": "是",
    "False": "否",
    "UB": "UniBoost",
    "pg": "V16-PG",
    "risk": "V17-PG",
    "pgSS": "V16-PG + D短优先",
    "committee": "V17-Guard",
    "oracle": "事后选择",
}
SG = ("e2e_pct", "p99_pct", "ttft_pct", "tpot_pct", "out_tps_pct")
TEXT = (
    "source",
    "scenario",
    "method",
    "load",
    "level",
    "choice",
    "safe",
    "baseline",
    "oracle",
)
MEASURES = (
    "decode_normal",
    "decode_pg",
    "gain",
    "interaction",
    "admit_arrival",
    "admit_short",
    "oracle_gain",
)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(rows, group, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group)].append(row)
    return [
        dict(
            zip(group, key),
            count=len(values),
            **{k: mean(float(r[k]) for r in values) for k in metrics},
        )
        for key, values in groups.items()
    ]


def warm_rows():
    warm = [r for r in read(view.BASE / "cells.csv") if r["suite"] == "Warm"]
    for prefix in ("", "guard_"):
        warm.extend(read(ROOT / (prefix + "warm_cells.csv")))
    return warm


def pages():
    cold = read(view.BASE / "external_percentiles.csv")
    warm = warm_rows()
    if len(cold) != 192 or len(warm) != 24:
        raise ValueError("incomplete experiment")
    for rows in (cold, warm):
        rows.sort(
            key=lambda r: (
                r["source"] == "azure_full",
                r["source"],
                r["scenario"] != "pd_disagg",
                r["load"] != "low",
                r["queues"],
                r["slice"],
                r["method"],
            )
        )
    for name, g in (
        ("外测总览", ("source", "scenario", "method")),
        ("负载与副本", ("source", "scenario", "load", "queues", "method")),
    ):
        yield (
            name,
            "短窗冷启动，延迟单位 ms。每个条件合并副本后算分位数，再等权平均。UniBoost 在首次更新前结束。",
            (*g, "count", *ALL),
            summarize(cold, g, ALL),
        )
    yield (
        "外测逐窗",
        "Q2 轮询分流并扩容。速率系数为相对原始请求流的倍数，TPS 为输出 token/s。",
        ("source", "scenario", "load", "queues", "slice", "scale", "method", *ALL),
        cold,
    )
    yield (
        "预热外测",
        "PD 分离 Q1，先回放 12 条历史，再计分 24 条。低 / 高使用同一段请求，预热仿真只保存五项指标。",
        ("source", "load", "scale", "method", *COMMON),
        warm,
    )
    changes = []
    for row in warm:
        if row["method"] == "UniBoost":
            continue
        for b in warm:
            if (
                b["method"] not in ("UniBoost", "V16-PG")
                or b["method"] == row["method"]
                or (row["source"], row["load"]) != (b["source"], b["load"])
            ):
                continue
            changes.append(
                {
                    "source": row["source"],
                    "load": row["load"],
                    "method": row["method"],
                    "baseline": b["method"],
                    **{
                        k.removesuffix("_ms") + "_pct": 100
                        * (float(row[k]) / float(b[k]) - 1)
                        for k in COMMON
                    },
                    "gain": float(row["reward"]) - float(b["reward"]),
                }
            )
    keys = ("method", "baseline")
    yield (
        "预热外测配对均值",
        "按单一基线逐条件计算相对变化，再对 6 个条件取平均。绿色为改善，橙色为回退。",
        (*keys, "count", *SG, "gain"),
        summarize(changes, keys, (*SG, "gain")),
    )
    yield (
        "预热外测配对明细",
        "每小组通过来源与负载配对。四舍五入前的值用于计算。",
        ("source", "load", *keys, *SG, "gain"),
        changes,
    )
    yield (
        "ServeGen 配对均值",
        "PD 分离，基线为动态 UniBoost。越界指 P99 上升超过 1% 或吞吐下降超过 1%。事后选择使用完工信息。",
        ("method", "level", "cells", "acted", "breaches", *SG, "gain"),
        read(ROOT / "summary.csv"),
    )
    cells = read(ROOT / "cells.csv")
    for row in cells:
        for key in ("e2e", "p99", "ttft", "tpot"):
            row[key + "_ms"] = 1000 * float(row[key])
    yield (
        "ServeGen 逐条件",
        "每条件 72 个计分请求。SS 和 SA 的 D 池分别按预计剩余长度、进入时间排序。",
        ("client", "level", "method", "choice", "safe", *COMMON, *SG, "gain"),
        cells,
    )
    yield (
        "跨池交互",
        "缩批收益为 V16-PG 相对同一 D 策略的回报差，交互项为两种 D 排序下的缩批收益之差。",
        (
            "client",
            "level",
            "admit_arrival",
            "admit_short",
            "interaction",
            "reverse",
            "decode_normal",
            "decode_pg",
            "decode_reverse",
            "oracle",
            "oracle_gain",
        ),
        read(ROOT / "interactions.csv"),
    )


def write_tables(out, tables, names=NAMES, labels=LABELS):
    with xlsxwriter.Workbook(out) as book:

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
            font_size=15, bold=True, font_color="white", bg_color="#152E45", indent=1
        )
        note = fmt(font_color="#385B6C", bg_color="#E2EDF2", indent=1)
        header = fmt(bold=True, font_color="#FFFFFF", bg_color="#136A71")
        good = book.add_format({"bg_color": "#D6F2E9", "font_color": "#105646"})
        bad = book.add_format({"bg_color": "#FFEADA", "font_color": "#9F4311"})
        styles = {}
        for index, (name, caption, keys, rows) in enumerate(tables):
            sheet = book.add_worksheet(name)
            sheet.set_zoom(85)
            sheet.hide_gridlines(2)
            sheet.set_tab_color(["#106c7b", "#5e71a5", "#aa7229"][(index // 3) % 3])
            end = len(keys) - 1
            sheet.set_default_row(23)
            sheet.merge_range(
                0,
                0,
                0,
                end,
                "UNI3SIM     /     " + name + "     ·     2026-12-16",
                title,
            )
            sheet.merge_range(1, 0, 1, end, caption, note)
            for i, h in enumerate((38, 32, 27)):
                sheet.set_row(i, h)
            sheet.freeze_panes(3, 2)
            sheet.autofilter(2, 0, len(rows) + 2, end)
            sheet.set_landscape()
            sheet.fit_to_pages(1, 0)
            sheet.repeat_rows(0, 2)
            for j, k in enumerate(keys):
                pct = k.endswith("_pct")
                text = (
                    "Δ " + k[:-4].upper().replace("OUT_TPS", "TPS")
                    if pct
                    else labels[k]
                )
                sheet.set_column(
                    j,
                    j,
                    23
                    if k
                    in (
                        "method",
                        "choice",
                        "oracle",
                        "admit_arrival",
                        "admit_short",
                        "decode_normal",
                        "decode_pg",
                    )
                    else 16,
                )
                sheet.write(2, j, text, header)
                if pct or k == "gain":
                    for sign in (1, -1):
                        better = (sign == 1) == (k in ("gain", "out_tps_pct"))
                        sheet.conditional_format(
                            3,
                            j,
                            len(rows) + 2,
                            j,
                            {
                                "type": "cell",
                                "criteria": ">" if sign == 1 else "<",
                                "value": sign * (0.000005 if pct else 1e-8),
                                "format": good if better else bad,
                            },
                        )
                form = (
                    "+0.000%;-0.000%;0.000%"
                    if pct
                    else "0.000000"
                    if k in MEASURES
                    else "0.000"
                    if k in ALL
                    else "General"
                )
                for i, r in enumerate(rows):
                    key = i % 2, form
                    if key not in styles:
                        styles[key] = fmt(
                            align="center",
                            bg_color="#F0F6FA" if i % 2 else "#FFFFFF",
                            num_format=form,
                            font_color="#19354C",
                        )
                    v = (
                        names.get(r[k], r[k])
                        if k in TEXT
                        else float(r[k]) / (100 if pct else 1)
                    )
                    sheet.write(i + 3, j, v, styles[key])


def write():
    write_tables(OUT, pages())
    view.poster(warm_rows(), warm=True)
    print(OUT)


if __name__ == "__main__":
    write()
