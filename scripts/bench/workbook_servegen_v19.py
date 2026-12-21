"""V19 paired results, attribution and frozen policy diagnostics."""

import csv
from statistics import mean

import workbook_servegen_v18 as previous

book = previous.book
ROOT = previous.ROOT.with_name("servegen_v19")
OUT = previous.OUT.with_name("servegen_v19.xlsx")
GROUPS = {
    "new": "新增客户",
    "fresh": "V18 回归",
    "holdout": "V17 回归",
    "teacher": "教师诊断",
}
NAMES = {
    **book.NAMES,
    "bound_P": "P 上限",
    "bound_joint": "联合上限",
    "PA": "V16-PG",
    "A": "SA",
    "P-only": "仅 P（回放）",
    "V19-A": "V19 固定 D 到达",
    "no offer": "未触发",
}
METRICS = (*book.COMMON, *book.SG, "gain")


def read(filename):
    with (ROOT / filename).open() as f:
        return list(csv.DictReader(f))


def rows(split):
    data = read(split + "/cells.csv")
    if split in ("fresh", "holdout"):
        data.extend(
            r for r in previous.read(split + "/cells.csv") if r["method"] == "V18"
        )
    for r in data:
        for k in ("e2e", "p99", "ttft", "tpot"):
            r[k + "_ms"] = float(r[k]) * 1000
    return data


def external():
    base = read("baselines.csv")
    result = read("external.csv")
    for r in previous.read("external.csv"):
        if r["method"] == "prior":
            base.append(dict(r, method="V18"))
    for row in base:
        ub = next(
            r
            for r in base
            if r["method"] == "UniBoost"
            and r["source"] == row["source"]
            and r["load"] == row["load"]
        )
        row["gain"] = float(row["reward"]) - float(ub["reward"])
        for key in book.COMMON:
            row[key.removesuffix("_ms") + "_pct"] = 100 * (
                float(row[key]) / float(ub[key]) - 1
            )
        row["safe"] = str(row["p99_pct"] <= 1 and row["out_tps_pct"] >= -1)
        row.setdefault("choice", row["method"])
    return sorted(
        base + result, key=lambda r: (r["source"], r["load"] == "high", r["method"])
    )


def pages():
    warm = external()
    summaries = []
    for split, label in [*GROUPS.items(), ("external", "冻结外测")]:
        data = warm if split == "external" else rows(split)
        for m in dict.fromkeys(r["method"] for r in data):
            selected = [r for r in data if r["method"] == m]
            summaries.append(
                dict(
                    source=label,
                    method=m,
                    cells=len(selected),
                    breaches=sum(r["safe"] != "True" for r in selected),
                    **{k: mean(float(r[k]) for r in selected) for k in METRICS},
                )
            )
    yield (
        "汇总",
        "PD 分离 Q1。先按客户和负载相对动态 UniBoost 算变化，再等权平均。延迟单位 ms。两项上限使用完工信息。",
        ("source", "method", "cells", "breaches", *METRICS),
        summaries,
    )
    yield (
        "预热外测",
        "每个条件先回放 12 条历史，再计分 24 条。V18 和 V19 均使用共用先验。未触发表示未收到缩批提案。",
        ("source", "load", "method", "choice", "safe", *METRICS),
        warm,
    )
    for split, label in GROUPS.items():
        yield (
            label,
            "每档 72 条请求。A、S、R 否决缩批，PA、PS、PR 接受缩批，末字母为 D 排序。V19 的动作按六批顺序展示，A 也含未触发。",
            ("client", "level", "method", "choice", "safe", *METRICS),
            rows(split),
        )
    yield (
        "事件执行",
        "每行是一批计分请求。改变完工数为保持相同 P 决策、将 D 改回到达顺序时完工时间不同的请求数。",
        (
            "source",
            "client",
            "level",
            "slice",
            "choice",
            "offers",
            "eligible",
            "applied",
            "guarded",
            "changed",
        ),
        [
            dict(r, source=label, slice=r["window"], offers=r["offered"])
            for split, label in GROUPS.items()
            if split != "teacher"
            for r in read(split + "/online.csv")
            if r["warm"] == "0"
        ],
    )
    yield (
        "阶段归因",
        "V19 相对 UniBoost 的请求平均时间差，单位 ms。正值为耗时增加。",
        (
            "source",
            "client",
            "level",
            "p_wait_ms",
            "p_run_ms",
            "kv_wait_ms",
            "link_wait_ms",
            "transfer_ms",
            "d_wait_ms",
            "d_run_ms",
        ),
        [
            dict(r, source=label)
            for split, label in GROUPS.items()
            if split != "teacher"
            for r in rows(split)
            if r["method"] == "V19"
        ],
    )
    yield (
        "跨池反转",
        "每个有提案的计分批独立计分。三列是给定 D 策略时接受缩批相对否决的回报差。末四列为相对同一 P 动作、D 到达排序时改变完工时间的请求数。",
        (
            "source",
            "client",
            "level",
            "slice",
            "p_A",
            "p_S",
            "p_R",
            "reverse",
            "d_change",
            *(f"changed_{m}" for m in ("S", "R", "PS", "PR")),
        ),
        [
            dict(r, source=label, slice=r["window"])
            for split, label in GROUPS.items()
            if split != "new"
            for r in read(split + "/interactions.csv")
        ],
    )

    yield (
        "可行性与上限",
        "1 表示存在满足约束的解。上限允许整档回退 UB。固定响应始终对提案给同一动作，事件响应逐批选择。",
        (
            "source",
            "client",
            "level",
            "method",
            "fixed_feasible",
            "feasible",
            "best_fixed",
            "best_event",
        ),
        [
            dict(
                r,
                source=GROUPS[r["split"]],
                method="仅 P" if r["menu"] == "P" else "联合",
            )
            for r in read("bounds.csv")
        ],
    )
    yield (
        "固定 P 后的 D 上限",
        "固定 V19 的 P 动作，仅事后优化 D。可行值为 0 时列出无约束最优，仍然越界。D 增量为相对 V19 的回报差。",
        (
            "source",
            "client",
            "level",
            "feasible",
            "baseline",
            "choice",
            "actual",
            "gain",
            "delta_d",
            "p99_pct",
            "out_tps_pct",
        ),
        [dict(r, source=GROUPS[r["split"]]) for r in read("downstream.csv")],
    )
    yield (
        "留一选型",
        "24 个教师评分组的留一结果。风险权重作用于预测超限部分，取效用最高版本。两套动作菜单独立选型。",
        (
            "method",
            "source",
            "baseline",
            "steps",
            "risk",
            "breaches",
            "gain",
            "utility",
            "e2e_pct",
            "p99_pct",
            "out_tps_pct",
        ),
        [
            dict(
                r,
                source={"local": "局部状态", "profile": "分布", "cross": "跨池状态"}[
                    r["context"]
                ],
                method="仅 P" if r["menu"] == "prefill" else "联合",
                baseline="单批" if r["kind"] == "burst" else "边际",
            )
            for r in read("cv.csv")
        ],
    )

    yield (
        "缩批净影响",
        "每批 12 个请求。在 D 策略相同时，接受缩批减去否决缩批。三种排序逐项配对，延迟用 ms。七项阶段差之和等于平均 E2E 差。",
        (
            "source",
            "client",
            "level",
            "slice",
            "method",
            "gain",
            "delta_mean",
            "delta_p99",
            "delta_tps",
            "p_wait_ms",
            "p_run_ms",
            "kv_wait_ms",
            "link_wait_ms",
            "transfer_ms",
            "d_wait_ms",
            "d_run_ms",
        ),
        [
            dict(
                r,
                source=GROUPS[r["split"]],
                slice=r["window"],
                method={"A": "D 到达", "S": "D 短优先", "R": "D 置信门"}[r["order"]],
            )
            for r in read("attribution.csv")
        ],
    )


def plot():
    plt = previous.plt
    font = previous.Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        previous.font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = previous.font_manager.FontProperties(
            fname=font
        ).get_name()
    fig, ax = plt.subplots(figsize=(12.5, 11), facecolor="#f5f8fa")
    fig.subplots_adjust(left=0.225, right=0.96, top=0.862, bottom=0.081)
    navy = "#17334b"
    fig.text(
        0.042,
        0.951,
        "V19   /   事件级决策的收益和风险",
        fontsize=21,
        color=navy,
        weight="bold",
    )
    fig.text(
        0.042,
        0.916,
        "相对动态 UniBoost 的百分比变化。绿色为改善，橙色为回退。右列为 P99 或吞吐越界的条件。",
        fontsize=11,
        color=navy,
    )
    data = []
    for split, label in list(GROUPS.items())[:3]:
        for r in rows(split):
            if r["method"] == "V19":
                data.append((label + "   " + r["client"], r["level"], r))
    for r in external():
        if r["method"] == "V19":
            data.append((book.NAMES.get(r["source"], r["source"]), r["load"], r))
    ax.set_axis_off()
    ax.set_xlim(-0.5, 5.55)
    ax.set_ylim(len(data) - 0.5, -0.5)
    for j, s in enumerate(["平均 E2E", "P99", "TTFT", "TPOT", "输出 TPS", "约束"]):
        ax.text(
            j,
            -1.15,
            s,
            color=navy,
            ha="center",
            va="center",
            weight="bold",
            fontsize=11,
        )
    for i, (ds, level, row) in enumerate(data):
        if i % 2 == 0:
            ax.text(
                -1.03,
                i + 0.5,
                ds,
                ha="right",
                va="center",
                fontsize=10,
                color=navy,
                weight="bold",
            )
        ax.text(
            -0.7,
            i,
            book.NAMES[level],
            ha="center",
            va="center",
            fontsize=10,
            color=navy,
        )
        for j, k in enumerate((*book.SG, "safe")):
            if k == "safe":
                ok = row[k] == "True"
                color, label = ("#eaf0f4", "通过") if ok else ("#ffb99f", "越界")
            else:
                value = float(row[k])
                gain = value if k == "out_tps_pct" else -value
                label = f"{value:+.2f}%" if abs(value) >= 0.005 else "≈0"
                color = (
                    ("#abe4d4" if gain > 0 else "#ffd0ae")
                    if abs(value) >= 0.005
                    else "white"
                )
            ax.add_patch(
                previous.Rectangle((j - 0.49, i - 0.46), 0.98, 0.92, facecolor=color)
            )
            ax.text(j, i, label, ha="center", va="center", fontsize=10, color=navy)
        if i % 2 == 1:
            ax.plot([-0.5, 5.5], [i + 0.5, i + 0.5], lw=0.65, c="#a9bcc7")
    fig.text(
        0.045,
        0.032,
        "P99 增幅超过 1% 或输出 TPS 降幅超过 1% 计越界。ServeGen 每档 72 条请求，外测每档 24 条。开发仿真。",
        fontsize=10,
        color=navy,
    )
    fig.savefig(OUT.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    labels = {
        **book.LABELS,
        "slice": "批次",
        "baseline": "对照或奖励口径",
        "actual": "V19 Δ 回报",
        "delta_d": "D 增量",
        "steps": "梯度步数",
        "risk": "风险权重",
        "delta_mean": "Δ E2E 均值",
        "delta_p99": "Δ P99",
        "delta_tps": "Δ TPS",
        "utility": "效用",
        "feasible": "事件可行",
        "fixed_feasible": "固定可行",
        "best_fixed": "固定 Δ 回报",
        "best_event": "事件 Δ 回报",
        "offers": "提案",
        "eligible": "D 竞争",
        "applied": "实际重排",
        "guarded": "被拦截",
        "changed": "改变完工数",
        "p_wait_ms": "P 排队",
        "p_run_ms": "P 执行",
        "kv_wait_ms": "KV 等待",
        "link_wait_ms": "链路等待",
        "transfer_ms": "KV 传输",
        "d_wait_ms": "D 排队",
        "d_run_ms": "D 执行",
        "p_A": "D 到达",
        "p_S": "D 短优先",
        "p_R": "D 置信门",
        "d_change": "切换 D 有影响",
        **{f"changed_{m}": m + " 受影响数" for m in ("S", "R", "PS", "PR")},
    }
    book.write_tables(OUT, pages(), NAMES, labels)
    plot()
