"""Standalone paired dashboard and static absolute-value comparison."""

import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiment_logs/serving/policy_bench/servegen_v16/comparison"
OUT = ROOT / "docs/assets"
SOURCES = {
    "burstgpt2_full": "BurstGPT2",
    "burstgpt3_full": "BurstGPT3",
    "azure_full": "Azure",
}
ACTORS = {"pd_disagg": "V16-PG", "colocated": "V10-Joint"}
METRICS = ("e2e_ms", "p99_ms", "out_tps", "ttft_ms", "tpot_ms")
LABELS = ("E2E mean ↓", "E2E P99 ↓", "Output TPS ↑", "TTFT ↓", "TPOT ↓")
DIGITS = (2, 2, 2, 2, 3)


def data():
    with (BASE / "cells.csv").open() as f:
        rows = [
            {**r, **{m: float(r[m]) for m in METRICS}}
            for r in csv.DictReader(f)
            if r["suite"] in ("External", "Warm")
        ]
    with (BASE / "means.csv").open() as f:
        summaries = list(csv.DictReader(f))
    if len(rows) != 204:
        raise ValueError("expected 192 external and 12 warm measurements")
    for r in rows:
        if r["source"] not in SOURCES or r["n"] != "24":
            raise ValueError("unexpected external observation")
    for r in summaries:
        if r["group"] not in SOURCES:
            continue
        subset = [
            x
            for x in rows
            if (x["source"], x["method"], x["scenario"], x["suite"])
            == (r["group"], r["method"], r["scenario"], r["suite"])
        ]
        if len(subset) != int(r["count"]) or any(
            abs(mean(x[k] for x in subset) - float(r[k])) > 1e-8 for k in METRICS
        ):
            raise ValueError("wrong rollup")
    return rows


def percentiles(rows):
    """Pool request distributions across replicas within each original window."""
    import numpy as np
    from compare_replicas import expand_cdf

    paths = {}
    v10 = BASE.parent.parent / "servegen_v10"
    names = {
        "joint": "V10-Joint",
        "fcfs": "FCFS",
        "sjf": "SJF",
        "uniboost": "UniBoost",
        "V16-PG": "V16-PG",
    }
    for folder in (v10, v10 / "baselines", BASE):
        for start in ("1000", "1500"):
            for line in (
                (folder / ("external_" + start) / "lanes.jsonl")
                .read_text()
                .splitlines()
            ):
                record = json.loads(line)
                ds, sc, q, load, m = record["key"]
                if m not in names or (m == "joint" and sc != "colocated"):
                    continue
                key = (ds, sc, str(q), load, start, names[m])
                if key in paths:
                    raise ValueError("duplicate lanes")
                paths[key] = record["lanes"]
    for r in rows:
        if r["suite"] != "External":
            continue
        lanes = paths.pop(
            tuple(
                r[k]
                for k in ("source", "scenario", "queues", "load", "slice", "method")
            )
        )
        if len(lanes) != int(r["queues"]):
            raise ValueError("incomplete replicas")
        streams = [
            (offset, json.loads(Path(rec["result_json"]).read_text()))
            for offset, rec in lanes.values()
        ]
        end = max(offset + raw["schedule_end_time_s"] for offset, raw in streams)
        for name, k in (
            ("latency_s", "e2e_ms"),
            ("ttft_s", "ttft_ms"),
            ("tpot_s", "tpot_ms"),
        ):
            values = 1000 * np.concatenate(
                [
                    expand_cdf(raw["metrics"]["latency_distributions"][name])
                    for _, raw in streams
                ]
            )
            if abs(values.mean() - r[k]) > 1e-7:
                raise ValueError("mean mismatch")
            if name == "latency_s":
                if (
                    len(values) != 24
                    or abs(np.percentile(values, 99) - r["p99_ms"]) > 1e-7
                ):
                    raise ValueError("p99 mismatch")
                r.update(
                    p50_ms=float(np.percentile(values, 50)),
                    p95_ms=float(np.percentile(values, 95)),
                    req_s=len(values) / end,
                )
            else:
                r[k.replace("_ms", "_p99_ms")] = float(np.percentile(values, 99))
    if paths:
        raise ValueError("unmatched lanes")
    with (BASE / "external_percentiles.csv").open("w", newline="") as out:
        cold = [r for r in rows if r["suite"] == "External"]
        writer = csv.DictWriter(out, fieldnames=list(cold[0]))
        writer.writeheader()
        writer.writerows(cold)


def poster(rows, *, warm=False):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle

    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    ink = "#152e45"
    muted = "#546c7e"
    fig = plt.figure(figsize=(14, 12.6), facecolor="#f3f6f8")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1400), ylim=(1260, 0))
    ax.axis("off")

    def text(x, y, s, sz=11, color=ink, align="left", cn=False):
        ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=sz,
            color=color,
            fontproperties=font if cn else None,
        )

    def box(x, y, w, h, fc):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, linewidth=0))

    box(0, 0, 1400, 121, ink)
    text(
        42,
        30,
        "UNI3SIM    /    QWEN3-4B     +     vLLM 0.11.0                                       EXTERNAL     BENCHMARK",
        10,
        "#98dace",
    )
    text(
        42,
        77,
        "V17 预热外测   /   不同负载下的调度表现"
        if warm
        else "BurstGPT 与 Azure   /   调度策略绝对指标",
        21,
        "white",
        cn=True,
    )
    text(
        1350,
        76,
        "PD 分离   ·   单副本   ·   24 条计分请求"
        if warm
        else "冷启动   ·   每行 8 个条件等权",
        12,
        "#c8e2e9",
        "right",
        True,
    )
    for i, (ds, label) in enumerate(SOURCES.items()):
        top = 143 + 335 * i
        text(45, top + 16, label, 16)
        text(
            1350,
            top + 16,
            "延迟单位 ms      /      吞吐单位 token/s",
            10,
            muted,
            "right",
            True,
        )
        for j, (sc, current) in enumerate(
            (("low", "V17-PG"), ("high", "V17-PG")) if warm else ACTORS.items()
        ):
            x = 42 + 666 * j
            box(x, top + 40, 650, 268, "white")
            box(x, top + 40, 650, 39, "#dfe8ee")
            text(
                x + 14,
                top + 59,
                (["低负载", "高负载"] if warm else ["PD 分离", "PD 共置"])[j],
                11,
                ink,
                cn=True,
            )
            xs = [x + 126 + k * 103 for k in range(5)]
            for a, l in zip(xs, LABELS, strict=True):
                text(a + 46, top + 59, l, 9, ink, "center")
            methods = (
                [current, "V17-Guard", "V16-PG", "UniBoost"]
                if warm
                else [current, "UniBoost", "FCFS", "SJF"]
            )
            groups = [
                [
                    r
                    for r in rows
                    if r["suite"] == ("Warm" if warm else "External")
                    and r["load" if warm else "scenario"] == sc
                    and r["source"] == ds
                    and r["method"] == m
                ]
                for m in methods
            ]
            for n, m in enumerate(methods):
                y = top + 105 + n * 55
                if not n:
                    box(x, y - 26, 4, 54, "#13786e")
                text(x + 14, y, m, 11, "#13786e" if not n else ink)
            for a, k, dec in zip(xs, METRICS, DIGITS, strict=True):
                values = [mean(float(r[k]) for r in g) for g in groups]
                best = (max if k == "out_tps" else min)(values)
                for n, val in enumerate(values):
                    y = top + 105 + n * 55
                    winner = abs(best - val) < 1e-9
                    if winner:
                        box(a, y - 20, 92, 40, "#daf1e8")
                    text(
                        a + 84,
                        y - 3,
                        f"{val:.{dec}f}",
                        10.5,
                        "#086755" if winner else ink,
                        "right",
                    )
                    box(
                        a + 7,
                        y + 11,
                        78 * val / max(values),
                        3,
                        "#1a937c" if winner else "#a8bfcd",
                    )
    text(
        43,
        1173,
        "绿色标注同组最优值，按未舍入数值判断。横条从零开始，仅在相同数据集与部署的同一列内比较。",
        11,
        ink,
        cn=True,
    )
    text(
        43,
        1207,
        "所有方法先处理 12 条历史请求。V17-Guard 仅在两版对同一缩批动作的优势估计均超过门槛时放行。每个条件 1 个窗口。"
        if warm
        else "2 个请求窗口 × 2 档负载 × 2 种副本数，先在每个条件内计算 P99。UniBoost 在短窗内未更新，预热结果见交互图。",
        10.5,
        muted,
        cn=True,
    )
    fig.savefig(
        OUT / ("servegen_v17_warm.png" if warm else "servegen_v16_external.png"),
        dpi=145,
    )
    plt.close(fig)


def main():
    rows = data()
    percentiles(rows)
    poster(rows)
    template = Path(__file__).with_suffix(".html").read_text()
    (OUT / "servegen_v16_external.html").write_text(
        template.replace("/*DATA*/", json.dumps(rows, ensure_ascii=False))
    )


if __name__ == "__main__":
    main()
