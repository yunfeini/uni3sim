"""Build numerical long-run workbook, paired block diagnostics and heatmap."""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = (
    Path(__file__).resolve().parents[2]
    / "experiment_logs/serving/policy_bench/servegen_v28/long"
)
idcols = ["source", "load", "method"]
metrics = [
    "e2e_mean_ms",
    "e2e_p99_ms",
    "ttft_mean_ms",
    "tpot_mean_ms",
    "batch_tps",
    "wall_tps",
]
legend = {
    "source": "来源",
    "load": "负载",
    "method": "算法",
    "panel": "范围",
    "cells": "场景数",
    "unsafe": "超限数",
    "span": "区间",
    "n": "请求数",
    "start_s": "开始 s",
    "end_s": "结束 s",
    "wall_s": "历时 s",
    "batch_tps": "批内输出 tok/s",
    "batch_s": "批内秒数",
    "busy_s": "非空秒数",
    "input_tokens": "输入 token",
    "output_tokens": "输出 token",
    "req_s": "请求/s",
    "out_tps": "非空输出 tok/s",
    "wall_tps": "全程输出 tok/s",
    "total_wall_tps": "全程总 tok/s",
    "handoffs": "交接数",
    "blocked": "KV 阻塞数",
    "tpot_n": "TPOT 样本",
    "role": "池",
    "window": "窗口",
    "samples": "完成样本",
    "gamma_samples": "累计样本",
    "gamma": "γ",
    "stream": "请求流 SHA256",
    "overlaps": "跨批未清空次数",
    "request_id": "请求 ID",
    "block": "批次",
    "index": "序号",
}
parts = {
    "p_wait": "P 排队",
    "p_run": "P 计算",
    "kv_wait": "KV 等待",
    "link_wait": "链路等待",
    "transfer": "传输",
    "d_wait": "D 排队",
    "d_run": "D 计算",
    "e2e": "E2E",
    "ttft": "TTFT",
    "tpot": "TPOT",
}


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def label(k):
    if k in legend:
        return legend[k]
    if k.endswith("_pct"):
        return label(k[:-4]).replace(" ms", "").replace(" tok/s", "") + " Δ%"
    for prefix, value in parts.items():
        if k == prefix:
            return value + " s"
        if k.startswith(prefix + "_"):
            return (
                value
                + " "
                + k[len(prefix) + 1 :].replace("at_p99", "尾部贡献").replace("_", " ")
            )
    return k


def convert(k, v):
    if v == "":
        return None
    if k in (
        "request_id",
        "stream",
        "span",
        "panel",
        "source",
        "method",
        "load",
        "role",
    ):
        return v
    try:
        return float(v)
    except ValueError:
        return v


def sheet(book, title, rows, cols=None, freeze=3):
    ws = book.create_sheet(title)
    cols = cols or list(rows[0])
    ws.append([label(k) for k in cols])
    ws.row_dimensions[1].height = 34
    for i, k in enumerate(cols, 1):
        c = ws.cell(1, i)
        c.fill = PatternFill("solid", fgColor="17344A" if i <= freeze else "126969")
        c.font = Font(name="Calibri", bold=True, color="FFFFFF")
        c.alignment = Alignment(vertical="center", wrap_text=True)
        letter = get_column_letter(i)
        ws.column_dimensions[letter].width = (
            max(17, min(len(label(k)) + 6, 32)) if k != "request_id" else 34
        )
        if k.endswith("_pct"):
            low, high = (
                ("F6B3A6", "95DACE")
                if "tps" in k or k == "req_s_pct"
                else ("95DACE", "F6B3A6")
            )
            ws.conditional_formatting.add(
                f"{letter}2:{letter}{len(rows) + 1}",
                ColorScaleRule(
                    start_type="num",
                    start_value=-10,
                    start_color=low,
                    mid_type="num",
                    mid_value=0,
                    mid_color="FFFFFF",
                    end_type="num",
                    end_value=10,
                    end_color=high,
                ),
            )
    for r in rows:
        ws.append([convert(k, r[k]) for k in cols])
    for cells in ws.iter_rows(min_row=2):
        for c, k in zip(cells, cols, strict=True):
            if isinstance(c.value, float):
                if k.endswith("_pct"):
                    c.number_format = '+0.00"%";-0.00"%";0.00"%"'
                elif not c.value.is_integer():
                    c.number_format = (
                        "0.000000"
                        if title in ("请求明细", "参数更新", "阶段分解")
                        else "#,##0.000"
                    )
            if c.row % 2 == 0 and not k.endswith("_pct"):
                c.fill = PatternFill("solid", fgColor="EFF6F8")
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = get_column_letter(freeze + 1) + "2"
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


def stability(periods):
    output = []
    for r in periods:
        if r["span"] != "test" or r["method"] == "uniboost":
            continue
        group = {s["span"]: s for s in periods if all(s[k] == r[k] for k in idcols)}
        for metric in metrics:
            k = metric + "_pct"
            values = np.array([float(group[f"b{i:02d}"][k]) for i in range(2, 12)])
            sign = 1 if "tps" in k else -1
            out = {i: r[i] for i in idcols}
            out.update(
                metric=metric,
                first_pct=group["first"][k],
                last_pct=group["last"][k],
                test_pct=r[k],
                wins=sum(values * sign > 1e-6),
                ties=sum(abs(values) <= 1e-6),
                losses=sum(values * sign < -1e-6),
                min_pct=values.min(),
                max_pct=values.max(),
            )
            output.append(out)
    with (root / "stability.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    return output


def plot(cells):
    data = [r for r in cells if r["method"] != "uniboost"]
    values = np.array([[float(r[k + "_pct"]) for k in metrics] for r in data])
    benefit = values * np.array([-1, -1, -1, -1, 1, 1])
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(benefit, cmap="RdYlGn", vmin=-12, vmax=12, aspect="auto", alpha=0.65)
    ax.set_xticks(
        range(6), ["Mean", "P99", "TTFT", "TPOT", "Batch tok/s", "Wall tok/s"]
    )
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(data)),
        [
            f"{r['source'].replace('_full', '').upper()}   {r['load']}   {r['method']}"
            for r in data
        ],
    )
    for i, row in enumerate(values):
        if i % 3 == 2:
            ax.axhline(i + 0.5, color="white", lw=3)
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:+.2f}%", ha="center", va="center", fontsize=10)
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle(
        "Long-run PD scheduling   /   Change vs UniBoost",
        x=0.035,
        y=0.975,
        ha="left",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.035,
        0.932,
        "240 scored requests per cell   •   Green indicates improvement   •   Color clipped at ±12%",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    fig.savefig(root / "long.png", dpi=160)
    plt.close(fig)


def build():
    cells = read("cells")
    periods = read("periods")
    book = Workbook()
    ws = book.active
    ws.title = "读表说明"
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 108
    for a, b in [
        (
            "UNI3SIM  |  长流验证",
            "Qwen3-4B · PD 分离 · Q1 · K4 · 8192 token · 4 种算法 × 3 个来源 × 2 档负载",
        ),
        (
            "批内吞吐",
            "批内输出吞吐按各批第一条到达至最后一条完工的时间区间并集计算，计入批内空闲，排除批间空闲。",
        ),
        (
            "删批敏感性",
            "每次去掉 1 个计分批次，重算其余 9 批的相对变化。列出最小与最大变化，sign_flip 表示正负反转。",
        ),
        (
            "样本",
            "源轨迹从 0 起算第 256 至 543 行。每批 24 条，前 2 批预热，后 10 批计分。全程保留策略状态。",
        ),
        (
            "时间",
            "批内按原始时间差与负载倍率到达，下一批从下一个 10 秒整点开始。批间可能空闲。",
        ),
        (
            "区间",
            "warm 表示预热，test 表示计分，first 与 last 为计分前后各五批。b00 到 b11 对应单批。",
        ),
        (
            "变化",
            "Δ% = (算法 / 同场景 UniBoost − 1) × 100。时延越低越好，吞吐越高越好。汇总按场景等权。",
        ),
        (
            "超限",
            "计分 P99 比基线高逾 1% 或批内输出吞吐低逾 1%。单批 P99 样本小，用于诊断。",
        ),
        (
            "吞吐",
            "非空输出吞吐用请求在系统内的时间区间并集作分母。全程吞吐按首条到达至末条完成计算。",
        ),
        (
            "分位数",
            "每格从 240 条请求直接计算，线性插值。TPOT 排除没有第二个输出 token 的请求。",
        ),
        (
            "阶段",
            "尾部贡献取构成 E2E P99 的两条请求并按相同权重插值。七项之和等于 E2E P99。",
        ),
        (
            "明细",
            "请求明细含预热，原始时间均为秒，diff_ms 为相对同请求基线的毫秒差。参数窗口为仿真时间。",
        ),
        (
            "限制",
            "每个来源仅一段轨迹，两档负载复用请求。长期重复突发不能证明持续饱和系统达到稳态。",
        ),
    ]:
        ws.append([a, b])
        ws.row_dimensions[ws.max_row].height = 35
        for c in ws[ws.max_row]:
            c.alignment = Alignment(vertical="center", wrap_text=True)
            c.fill = PatternFill(
                "solid",
                fgColor="17344A"
                if c.row == 1
                else "E6F3F4"
                if c.row % 2 == 0
                else "FFFFFF",
            )
            c.font = Font(
                color="FFFFFF" if c.row == 1 else "14334A",
                bold=c.column == 1 or c.row == 1,
            )
    sheet(book, "综合变化", read("summary"), freeze=2)
    sheet(
        book,
        "绝对指标",
        cells,
        idcols
        + [
            "n",
            *metrics,
            "req_s",
            "out_tps",
            "batch_s",
            "total_wall_tps",
            "wall_s",
            "busy_s",
            "input_tokens",
            "output_tokens",
            "tpot_n",
            "handoffs",
            "blocked",
            "unsafe",
        ],
    )
    sheet(
        book,
        "场景变化",
        cells,
        idcols + [k for k in cells[0] if k.endswith("_pct")] + ["unsafe"],
    )
    sheet(
        book,
        "延迟分布",
        cells,
        idcols
        + [
            k
            for k in cells[0]
            if k.startswith(("e2e_", "ttft_", "tpot_")) and k.endswith("_ms")
        ],
    )
    sheet(
        book,
        "阶段分解",
        cells,
        idcols
        + [
            k
            for k in cells[0]
            if k.endswith("_ms") and not k.startswith(("e2e_", "ttft_", "tpot_"))
        ],
    )
    sheet(book, "删批敏感性", read("sensitivity"))
    sheet(book, "前后与胜负", stability(periods))
    sheet(
        book,
        "各批指标",
        periods,
        idcols + ["span", "n", *metrics, *[k + "_pct" for k in metrics], "unsafe"],
        4,
    )
    sheet(book, "调度审计", read("audit"))
    sheet(book, "参数更新", read("gamma"))
    sheet(book, "请求明细", read("paths"))
    book.save(root / "long.xlsx")
    wb = load_workbook(root / "long.xlsx", read_only=True)
    assert wb["请求明细"].max_row == 6913 and wb["绝对指标"].max_row == 25
    wb.close()
    plot(cells)


if __name__ == "__main__":
    build()
