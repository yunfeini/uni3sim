"""Export paired deltas, admission behavior, native paths, and training statistics."""

import math

import openpyxl
import report_servegen_v23 as report
import workbook_servegen_v17 as book

ROOT = report.ROOT
OUT = book.OUT.with_name("servegen_v23.xlsx")
NAMES = {
    **book.NAMES,
    "Roll": "滚动 V21",
    "warm": "教师 + PPO",
    "scratch": "纯 PPO",
    "bc": "教师监督",
    "External": "BurstGPT / Azure",
}
LABELS = {
    **book.LABELS,
    "scenario": "集合",
    "cells": "档数",
    "events": "决策次数",
    "changes": "集合变化",
    "outside": "超出旧交换范围",
    "vs_bc": "与监督分歧",
    "utility": "带罚效用",
    "breaches": "越界档数",
    "round": "采样轮次",
    "greedy_shift": "更新后集合变化",
    "changed": "探索集合变化",
    "mean_entropy": "平均条件熵之和",
    "clipped_fraction": "超裁剪区间占比",
    "weight_delta": "权重差范数",
    "anchor": "教师损失系数",
    "approx_kl": "近似 KL",
    "baseline": "请求 ID",
    "rank": "当前慢序",
    "base_rank": "基线慢序",
    "skipped": "被挤出次数",
    "tokens": "输出长度",
    "base_ms": "基线 E2E ms",
    "diff_ms": "Δ E2E ms",
    "p_wait_ms": "Δ P 排队",
    "p_run_ms": "Δ P 执行",
    "kv_wait_ms": "Δ KV 等待",
    "link_wait_ms": "Δ 链路等待",
    "transfer_ms": "Δ 传输",
    "d_wait_ms": "Δ D 排队",
    "d_run_ms": "Δ D 执行",
}


def pages():
    rows = book.read(ROOT / "summary.csv")
    for r in rows:
        r["scenario"] = r["suite"]
    yield (
        "配对结果",
        "各档等权，相对同输入动态 UniBoost。延迟下降、吞吐上升为改善。Δ 回报未扣越界罚分。",
        (
            "scenario",
            "method",
            "cells",
            "breaches",
            *report.PCTS,
            "gain",
            "utility",
            "events",
            "changes",
        ),
        rows,
    )
    cells = book.read(ROOT / "comparison.csv")
    for suite, label in [("ServeGen", "独立验证"), ("External", "冻结外测")]:
        data = [r for r in cells if r["suite"] == suite]
        yield (
            label,
            "每档 24 条。延迟单位 ms，输出 TPS 为 token/s。P99 增幅或吞吐降幅超过 1% 即越界。",
            (
                "source",
                "load",
                "method",
                *report.METRICS,
                *report.PCTS,
                "gain",
                "utility",
                "safe",
                "events",
                "changes",
            ),
            data,
        )
    data = [dict(r, scenario=r["suite"]) for r in cells if r["outside"] != ""]
    yield (
        "入选集合",
        "在各模型自己的轨迹上重算。旧交换只允许用集合外最短替换集合内最长。分歧数以纯监督模型为对照。",
        (
            "scenario",
            "source",
            "load",
            "method",
            "events",
            "changes",
            "outside",
            "vs_bc",
        ),
        data,
    )
    updates = book.read(ROOT / "updates.csv")
    for r in book.read(ROOT / "behavior.csv"):
        (rec,) = [
            u
            for u in updates
            if u["method"] == r["method"] and int(u["step"]) + 1 == int(r["round"])
        ]
        assert r["events"] == rec["events"] and r["changed"] == rec["changes"]
        rec.update(r)
    yield (
        "在线训练",
        "同轮更新前后在相同观测上比较确定性入选集合。训练效用包含每个客户的首个短批次。",
        (
            "method",
            "round",
            "events",
            "changed",
            "outside",
            "greedy_shift",
            "weight_delta",
            "approx_kl",
            "clipped_fraction",
            "mean_entropy",
            "anchor",
            "utility",
        ),
        updates,
    )
    traces = [dict(r, baseline=r["request"]) for r in book.read(ROOT / "paths.csv")]
    yield (
        "请求归因",
        "ServeGen 按请求配对。各阶段变化单位 ms。被挤出指在当次原序空槽内却未入选，慢序从最慢开始。",
        (
            "method",
            "source",
            "load",
            "baseline",
            "rank",
            "base_rank",
            "skipped",
            "tokens",
            "base_ms",
            "e2e_ms",
            "diff_ms",
            *(s + "_ms" for s in report.sim.audit.STAGES),
        ),
        traces,
    )


def render():
    tables = list(pages())
    book.write_tables(OUT, tables, NAMES, LABELS)
    wb = openpyxl.load_workbook(OUT, read_only=True, data_only=True)
    for name, _, keys, rows in tables:
        for r, values in zip(
            rows, wb[name].iter_rows(min_row=4, values_only=True), strict=True
        ):
            for k, v in zip(keys, values, strict=True):
                if k in book.TEXT:
                    assert v == NAMES.get(r[k], r[k])
                else:
                    expected = float(r[k]) / (100 if k.endswith("_pct") else 1)
                    assert math.isclose(v, expected, abs_tol=1e-10)
        print(name, len(rows))
    wb.close()


if __name__ == "__main__":
    render()
