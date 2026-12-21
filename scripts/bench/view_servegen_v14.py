"""Standalone report for the twelve validation decision trees."""

HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ServeGen V14 · 何时缩小 Prefill 批次</title>
<style>
*{box-sizing:border-box}body{font:15px/1.6 system-ui,sans-serif;color:#17324b;background:#f4f7fa;max-width:1100px;margin:auto;padding:3vw;font-variant-numeric:tabular-nums}
h1{font-size:clamp(24px,3.4vw,38px);letter-spacing:-.03em;margin:8px 0}
small{letter-spacing:.14em;font-weight:700;color:#076b61}
details{border:1px solid #d7e2ea;background:white;margin:12px 0;border-radius:10px}
summary{padding:16px;cursor:pointer;font-weight:bold}
summary span{float:right;color:#116352}
article{padding:0 18px 12px}section{overflow-x:auto;margin:12px 0 16px;border-left:3px solid #96abbc;padding-left:12px}
table{font-size:14px;width:100%;text-align:right;white-space:nowrap;border-collapse:collapse}
th,td{padding:6px 8px;border-top:1px solid #e3ebf2}th{background:#f0f5f9}
th:first-child,td:first-child{text-align:left}
tr.best{background:#e2f7ee}tr:hover{background:#e6eeff}strong{color:#1c56a0}em{color:#9e3819;font-style:normal}
@media(max-width:720px){summary span{display:block;float:none}}
</style>
<small>UNI3SIM　/　SERVEGEN V14　/　PD 分离</small>
<h1>何时缩小 Prefill 批次？</h1>
<p>展开每个验证窗口，按时间查看真实竞争。每行都是一条独立轨迹，此前一直选择 Wait，直至该次竞争才延后部分请求。每批最多干预一次。候选以输入 token 数显示，短输入优先。</p>
<p>所有变化相对于本批始终放行。回报和活跃 TPS 越高越好，时间越短越好。<strong>蓝字</strong>标明实际选择，绿色底纹标明按回报选取的事后上限。<em>越界</em>表示 P99 增幅超过 1% 或活跃 TPS 降幅超过 1%。</p>
"""


def write(path, cases):
    body = [HEADER]
    for c, l, events, values, choices in sorted(cases, key=lambda r: (r[1], r[0])):
        selected = {k: choices[k] for k in ("width", "teacher", "ppo")}
        best = choices["any"]

        def marks(key, selected=selected):
            return "　".join(
                name
                for name, method in (
                    ("V13", "width"),
                    ("教师预训", "teacher"),
                    ("PPO", "ppo"),
                )
                if selected[method] == key
            )

        gains = "　".join(
            f"{name} {values[choices[k]]['gain']:+.4f}"
            for name, k in [
                ("V13", "width"),
                ("教师预训", "teacher"),
                ("PPO", "ppo"),
                ("上限", "any"),
            ]
        )
        body.append(
            f"<details {'open' if (c, l) == (92, 'high') else ''}><summary>客户 {c}　{'高' if l == 'high' else '低'}强度<span>{gains}</span></summary><article>"
        )
        body.append(
            f"<div>全程 Wait　Δ回报 0　<strong>{marks((-1, 0))}</strong>{'　事后最优' if best == (-1, 0) else ''}</div>"
        )
        for i, o in enumerate(events):
            run, queue, reserve, blocked = o["pressure"]
            inputs = sorted(o["prompt"])
            body.append(
                f"<section><b>第 {i + 1} 次竞争　{1000 * o['elapsed']:.2f} ms</b>　D 运行 {4 * run:g}　排队 {4 * queue:g}　预留 {4 * reserve:g}　交接{'阻塞' if blocked else '畅通'}"
            )
            body.append(
                "<table><tr><th>本次放行输入</th><th>Δ回报</th><th>E2E</th><th>P99</th><th>活跃 TPS</th><th>TTFT</th><th>TPOT</th><th>选择</th></tr>"
            )
            for n in range(1, len(inputs)):
                key = i, n
                s = values[key]
                label = " + ".join(map(str, inputs[:-n]))
                body.append(
                    f'<tr class="{"best" if key == best else ""}"><td>{label}</td><td>{s["gain"]:+.5f}</td>'
                )
                for m in ("e2e", "p99", "out_tps", "ttft", "tpot"):
                    body.append(f"<td>{s[m + '_pct']:+.2f}%</td>")
                body.append(
                    f"<td><strong>{marks(key)}</strong>{'' if s['safe'] else ' <em>越界</em>'}</td></tr>"
                )
            body.append(
                f"</table>Wait 放行全部　{' + '.join(map(str, inputs))}</section>"
            )
        body.append("</article></details>")
    path.write_text("\n".join([*body, "</html>"]), encoding="utf-8")
