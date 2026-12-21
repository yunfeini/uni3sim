"""Self-contained policy comparison and request attribution for the V15 report."""

import csv
import json
from pathlib import Path

import servegen_v15 as run

NAMES = {
    "SA": "SA",
    "v14": "V14",
    "full_pre": "V15 监督",
    "release": "V15 策略梯度",
    "bounded": "容量约束",
    "map_gamma": "γ 地图",
    "map_g8_xy": "Gauss8 地图",
    "cell_vs_ub": "逐条件上限",
    "period_vs_ub": "逐批上限",
}
HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V15 · 策略地图与跨池收益</title>
<style>
*{box-sizing:border-box}body{font:15px/1.65 system-ui,sans-serif;color:#192e40;background:#f4f6fa;margin:0}
main{max-width:1120px;margin:35px auto;padding:0 18px}h1{font-weight:650;line-height:1.3}
h2{font-size:20px;margin-top:27px}small,p{color:#465972}small{display:block}
section{background:white;border:1px solid #dce3ea;border-radius:12px;padding:16px;margin:12px 0}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{white-space:nowrap;padding:6px;text-align:right;border-bottom:2px solid white}
th{background:#e9eef4}td:first-child,th:first-child{text-align:left}
div{overflow:auto}summary{cursor:pointer;font-weight:600;padding:10px 0}
select{font:inherit;padding:4px;border-radius:6px;border:1px solid #bccddd;background:white}
b{font-weight:600;color:#146564}i{font-style:normal;color:#a43d19}
</style><main><small>UNI3SIM　/　SERVEGEN V15　/　PD 分离</small>
<h1>跨池调度能带来多少收益？</h1>
<p>每行与动态 UniBoost 比较。绿色表示改善，橙色表示退化，颜色深浅表示幅度。回报和活跃 TPS 越高越好，其余指标越低越好。末两行为使用完工信息的事后上限，允许整个条件回退到 UniBoost。</p>
<label>筛选客户　<select onchange="document.querySelectorAll('section').forEach(s=>s.hidden=this.value!='all'&&s.dataset.id!=this.value)">
<option value="all">全部客户</option>"""
COLS = ("gain", "e2e_pct", "p99_pct", "out_tps_pct", "ttft_pct", "tpot_pct")


def metric(key, value):
    v = float(value)
    good = v if key in ("gain", "out_tps_pct") else -v
    color = "26,159,139" if good >= 0 else "234,128,65"
    limit = 0.025 if key == "gain" else 0.25 if key == "tpot_pct" else 4.0
    alpha = min(1, abs(v) / limit) * 0.34
    label = f"{v:+.5f}" if key == "gain" else f"{v:+.3f}%"
    return f'<td style="background:rgba({color},{alpha:.2f})">{label}</td>'


def detail(events):
    body = [
        "<details><summary>逐批查看平均延迟归因 · 相对 SA，单位 ms</summary>",
        "<small>每项为组内变化之和除以整批请求数。四组相加为 E2E 均值变化。仅列出实际干预的批次，序号从 1 开始。</small>",
        "<div><table><tr><th>批次</th><th>策略</th><th>第几次竞争</th><th>延后个数</th><th>放行组</th><th>延后组</th><th>后续组</th><th>此前组</th><th>合计</th><th>P99 变化</th></tr>",
    ]
    for r in sorted(events, key=lambda r: int(r["j"])):
        if not int(r["held"]):
            continue
        parts = [float(r[k]) for k in ("admitted", "deferred", "following", "prior")]
        columns = [int(r["j"]) + 1, NAMES[r["method"]], int(r["index"]) + 1, r["held"]]
        body.append(
            "<tr>"
            + "".join(f"<td>{v}</td>" for v in columns)
            + "".join(
                f"<td>{v:+.2f}</td>" for v in [*parts, sum(parts), float(r["tail"])]
            )
            + "</tr>"
        )
    return "".join(body) + "</table></div></details>"


def tail_table(rows):
    fields = (
        "p_wait",
        "p_run",
        "kv_wait",
        "link_wait",
        "transfer",
        "d_wait",
        "d_run",
        "p99_ms",
        "deferred",
        "following",
    )
    body = [
        "<details><summary>合并 P99 的变化来自哪里 · 相对 SA，单位 ms</summary>",
        "<small>前七列按服务阶段相加得到合计。最后两列按请求分组，展示延后与后续执行两组的贡献，不能再与前七列相加。正数为延迟增加。</small>",
        "<div><table><tr><th>策略</th><th>P 等待</th><th>P 运行</th><th>KV 阻塞</th><th>链路等待</th><th>传输</th><th>D 等待</th><th>D 运行</th><th>合计</th><th>延后组</th><th>后续组</th></tr>",
    ]
    for r in rows:
        body.append(
            f"<tr><td>{NAMES[r['method']]}</td>"
            + "".join(f"<td>{float(r[k]):+.2f}</td>" for k in fields)
            + "</tr>"
        )
    return "".join(body) + "</table></div></details>"


def write(a):
    def read(name):
        with (a.root / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    routes = json.loads((a.root / "routes.json").read_text())
    events = read("events")
    cells = read("cells")
    tails = read("tails")
    customers = sorted(
        {(r["cohort"], r["client"]) for r in cells},
        key=lambda v: (v[0] != "holdout", int(v[1])),
    )
    body = [HEADER]
    for cohort, c in customers:
        body.append(f'<option value="{c}">{c}</option>')
    body.append("</select></label>")
    for cohort, c in customers:
        label = "新留出" if cohort == "holdout" else "开发"
        body.append(f'<section data-id="{c}"><h2>{label}客户 {c}</h2>')
        for r in routes:
            if str(r["client"]) == c:
                name = NAMES["map_" + r["kind"]]
                body.append(
                    f"<small>{name}　近邻 {r['neighbors']}　→　{NAMES[r['policy']]}</small>"
                )
        for level, title in (("high", "高强度"), ("low", "低强度")):

            def subset(rows, level=level, c=c):
                return [r for r in rows if r["client"] == c and r["level"] == level]

            tab = {r["method"]: r for r in subset(cells)}
            body.append(
                f"<h3>{title} · 72 条请求</h3><div><table><tr><th>策略</th><th>干预 / 6</th><th>Δ 回报</th><th>E2E</th><th>P99</th><th>活跃 TPS</th><th>TTFT</th><th>TPOT</th><th>约束</th></tr>"
            )
            for key, name in NAMES.items():
                row = tab[key + "/UB"]
                safe = "<b>通过</b>" if row["safe"] == "True" else "<i>越界</i>"
                body.append(
                    f"<tr><td>{name}</td><td>{row['acted']}</td>"
                    + "".join(metric(k, row[k]) for k in COLS)
                    + f"<td>{safe}</td></tr>"
                )
            body.append(
                "</table></div>" + tail_table(subset(tails)) + detail(subset(events))
            )
        body.append("</section>")
    path = Path(__file__).resolve().parents[2] / "docs/assets/servegen_v15.html"
    path.write_text("".join(body) + "</main></html>")


if __name__ == "__main__":
    write(run.options())
