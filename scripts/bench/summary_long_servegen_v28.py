"""Export a readable paired benchmark with absolute values and robustness checks."""

import csv
from pathlib import Path

root = (
    Path(__file__).resolve().parents[2]
    / "experiment_logs/serving/policy_bench/servegen_v28/long"
)


def read(key):
    with (root / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    lines = [
        "# UNI3SIM 长时间重复突发验证",
        "",
        "Qwen3-4B，PD 分离，单队列，P、D 各 4 个并发位，预算 8192 token。冻结 V25、V27、V28，参照同请求流的 UniBoost。各来源使用从 0 计数的第 256 至 543 条请求，每批 24 条，前 2 批预热，后 10 批计分。各场景按 240 条请求直接计算分位数。低高负载复用请求，不能当成两次独立抽样。每个来源只取一段，结果用于比较该段轨迹。",
        "",
        "批内到达时间差除以负载倍率，Azure 低高分别为 0.1 和 1，BurstGPT2 为 16 和 64，BurstGPT3 为 8 和 32。每批从 10 秒边界启动，调度状态跨批保留。批内吞吐按各批首条到达至末条完成的时间区间并集计算，墙钟吞吐按整段仿真时间计算，含批间空闲。均为输出 token/s。TPOT 排除没有第二个 token 的请求。",
        "",
    ]

    def table(title, headers, records):
        lines.extend(
            [
                "## " + title,
                "",
                "|" + "|".join(headers) + "|",
                "|---|" + "---:|" * (len(headers) - 1),
            ]
        )
        lines.extend("|" + "|".join(map(str, row)) + "|" for row in records)
        lines.append("")

    cells = read("cells")
    audit = read("audit")
    assert len(audit) == len(cells) == 24
    assert all(int(r["n"]) == 240 for r in cells)

    def name(r):
        return r["source"].replace("_full", "").upper() + (
            " 高" if r["load"] == "high" else " 低"
        )

    def f(r, keys, pct=False):
        return [
            format(float(r[k + ("_pct" if pct else "")]), "+.2f" if pct else ".3f")
            for k in keys
        ]

    fields = [
        "e2e_mean_ms",
        "e2e_p99_ms",
        "ttft_mean_ms",
        "tpot_mean_ms",
        "batch_tps",
        "wall_tps",
    ]
    labels = ["Mean", "P99", "TTFT", "TPOT", "批内吞吐", "墙钟吞吐"]
    lines.extend(
        [
            "各场景相对 UniBoost 的变化等权平均，时延下降、吞吐上升为改善。超限表示 P99 上升超过 1% 或批内吞吐下降超过 1%。",
            "",
        ]
    )
    table(
        "相对变化 (%)",
        ["范围", "算法", *labels, "超限"],
        [
            [
                r["panel"],
                r["method"],
                *f(r, fields, True),
                r["unsafe"] + "/" + r["cells"],
            ]
            for r in read("summary")
            if r["method"] != "uniboost"
        ],
    )
    table(
        "各场景实测值（时延 ms）",
        ["场景", "算法", *labels, "P95", "TTFT P99", "TPOT P99", "请求/s"],
        [
            [
                name(r),
                r["method"],
                *f(r, [*fields, "e2e_p95_ms", "ttft_p99_ms", "tpot_p99_ms", "req_s"]),
            ]
            for r in cells
        ],
    )
    table(
        "各场景相对变化 (%)",
        ["场景", "算法", *labels],
        [
            [name(r), r["method"], *f(r, fields, True)]
            for r in cells
            if r["method"] != "uniboost"
        ],
    )
    lines.extend(
        [
            "每次移除一个计分批次，重算其余 216 条请求相对同批基线的变化。范围跨零表示单批可能改变结论。此检查没有重演删除后策略状态的变化。",
            "",
        ]
    )
    sens = read("sensitivity")
    table(
        "逐批剔除敏感性 (%)",
        ["场景", "算法", "指标", "最小", "最大", "方向反转"],
        [
            [
                name(r),
                r["method"],
                r["metric"],
                f"{float(r['omit_min_pct']):+.2f}",
                f"{float(r['omit_max_pct']):+.2f}",
                r["sign_flip"],
            ]
            for r in sens
            if r["metric"] in fields[:2]
        ],
    )
    table(
        "运行审计（包含预热）",
        [
            "场景",
            "算法",
            "仿真秒数",
            "跨批未清空",
            "P γ 变化",
            "D γ 变化",
            "P 竞争",
            "D 竞争",
            "P 改选",
            "D 改选",
        ],
        [
            [
                name(r),
                r["method"],
                f"{float(r['duration_s']):.2f}",
                r["overlaps"],
                *[
                    r[p + "_" + k] or "—"
                    for k in ("gamma_changes", "events", "swaps")
                    for p in ("prefill", "decode")
                ],
            ]
            for r in audit
        ],
    )
    lines.extend(
        [
            "按池从完成请求重建服务时间样本，复算 γ 并匹配仿真记录。竞争及改选列只统计学习策略，改选表示策略计划选入的集合相对同长度原前缀发生变化。budget_cuts 另记因运行中提示占用预算而未全部启动的次数。各场景持续保留策略状态，有批间空闲，不能据此判断持续饱和下的稳态表现。",
            "",
        ]
    )
    (root / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
