"""Export raw, paired and tail-stage metrics with probe and PPO evidence."""

import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile

import workbook_long_servegen_v28 as old
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

root = old.root.parent.with_name("servegen_v29")
keys = [
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "ttft_mean_ms",
    "ttft_p99_ms",
    "tpot_mean_ms",
    "tpot_p99_ms",
    "wait_cvar_ms",
    "batch_tps",
    "wall_tps",
    "req_s",
]


def read(name):
    with (root / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def build():
    book = Workbook()
    intro = book.active
    intro.title = "读表说明"
    intro.column_dimensions["A"].width = 24
    intro.column_dimensions["B"].width = 115
    for a, b in [
        (
            "V29 · 调度验证",
            "Qwen3-4B · 单队列 PD 分离 · K=4 · 每步 8192 token。所有模型冻结后统一评估。",
        ),
        (
            "训练",
            "只使用 ServeGen。V29 在 V28 的 P 排序器上增加一个学习型分数修正项，D 保持冻结。",
        ),
        ("对照", "v29_bc 仅蒸馏，v29_plain 在同一起点做 PPO，v29 另增加等待尾部回报。"),
        (
            "重复突发",
            "每格 288 个请求，先预热 48 个，再计分 240 个，低高负载复用请求。",
        ),
        (
            "连续到达",
            "独立轨迹段，预热 24 个，计分 120 个。19.75 秒起按原始高负载倍率连续到达，统计每个 10 秒边界的积压。",
        ),
        (
            "口径",
            "各格直接计算分位数。相对变化为相对同流 UniBoost 的百分比。各场景等权。延迟越低越好，吞吐越高越好。",
        ),
        (
            "吞吐",
            "重复突发使用批内输出 token/s，连续流使用含空闲的整段输出 token/s。超限为吞吐下降或 P99 上升超过 1%。",
        ),
        (
            "尾部等待",
            "按 P 排队、KV 等待、D 排队之和从高到低取前 10% 再求平均，单位 ms。排除链路排队与传输。",
        ),
        (
            "分支实验",
            "单请求改善为原请求耗时减干预后耗时，单位 ms。整批收益相对 UB，以百分点计，正数为改善。",
        ),
        (
            "跨窗校验",
            "同一步完成且跨越边界的请求未记录内部顺序。检查是否存在与所有 γ 更新同时一致的排列。",
        ),
        (
            "明细",
            "压缩包内 paths.csv 为逐请求轨迹，时间单位秒，含预热。periods.csv 含前半段与后半段。",
        ),
    ]:
        intro.append([a, b])
        intro.row_dimensions[intro.max_row].height = 29
        for c in intro[intro.max_row]:
            c.fill = PatternFill(
                "solid", fgColor="16475C" if c.column == 1 else "E9F3F4"
            )
            c.font = Font(
                color="FFFFFF" if c.column == 1 else "142F41", bold=c.column == 1
            )
    old.legend.update(
        wait_cvar_ms="尾部等待 ms",
        p_queue="P 排队",
        d_queue="D 排队",
        active="未完成",
        sign_flip="变号",
    )
    old.sheet(book, "外测汇总", read("summary"), freeze=2)
    for title, key in (("ServeGen相对变化", "servegen"), ("修正幅度消融", "scales")):
        metrics = {
            "e2e": "e2e_mean_ms",
            "p99": "e2e_p99_ms",
            "out_tps": "batch_tps",
            "ttft": "ttft_mean_ms",
            "tpot": "tpot_mean_ms",
        }
        rows = [
            {(metrics[k] + "_pct" if k in metrics else k): v for k, v in r.items()}
            for r in read(key)
        ]
        old.sheet(book, title, rows, freeze=2)
    files = [
        "scales",
        "scale_stress",
        "scale_validation",
        "summary",
        "servegen",
        "validation",
        "stress",
        "updates",
        "continuous/carry",
    ]
    for folder, label in (("long", "突发"), ("continuous", "连续")):
        files.extend(
            folder + "/" + n for n in ("cells", "periods", "audit", "paths", "gamma")
        )
        cells = read(folder + "/cells")
        old.sheet(book, label + "绝对指标", cells, old.idcols + ["n", *keys, "unsafe"])
        old.sheet(
            book,
            label + "相对变化",
            cells,
            old.idcols + [k + "_pct" for k in keys] + ["unsafe"],
        )
        old.sheet(
            book,
            label + "阶段",
            cells,
            old.idcols
            + [k for k in cells[0] if k.endswith(("_at_p99_ms", "_mean_ms"))],
        )
        old.sheet(
            book,
            label + "前后半段",
            read(folder + "/periods"),
            old.idcols + ["span", "n", *keys],
            4,
        )
        old.sheet(book, label + "审计", read(folder + "/audit"))
    old.sheet(book, "跨窗积压", read("continuous/carry"))
    old.sheet(book, "训练记录", read("updates"), freeze=2)
    probes = []
    for row in json.loads((root / "probes.json").read_text()):
        probes.append(
            {
                **{k: row[k] for k in ("step", "client", "event", "prompt", "skips")},
                **{k + "_saved_ms": v for k, v in row["effect"].items()},
                **dict(
                    zip(
                        ["mean_gain_pp", "p99_gain_pp", "tps_gain_pp"],
                        row["gain"],
                        strict=True,
                    )
                ),
            }
        )
    old.sheet(book, "单动作干预", probes)
    book.save(root / "V29.xlsx")
    wb = load_workbook(root / "V29.xlsx", read_only=True)
    assert wb["连续绝对指标"].max_row == 16 and wb["突发绝对指标"].max_row == 31
    wb.close()
    with ZipFile(root / "details.zip", "w", compression=ZIP_DEFLATED) as z:
        for name in [f + ".csv" for f in files] + [
            "V29.xlsx",
            "probes.json",
            "distill.json",
            "final.json",
        ]:
            z.write(root / name, name)


if __name__ == "__main__":
    build()
