"""Self-contained action inspector for the held-out native branches."""

from pathlib import Path

HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ServeGen V13 · Prefill 准入实验</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:3vw;max-width:1160px;background:#f4f7f9;color:#142b39;
font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(24px,3.4vw,38px);letter-spacing:-.03em;margin:10px 0}
small{letter-spacing:.12em;font-weight:700;color:#11695d}
p{margin:8px 0 15px}summary{cursor:pointer;padding:16px 18px;font-weight:650}
summary span{float:right;color:#126552}details{border:1px solid #dae3e7;
margin:10px 0;border-radius:10px;background:white}section{overflow:auto;padding:0 18px 15px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
th,td{padding:8px 10px;text-align:right;border-top:1px solid #e4ebee}
th:first-child,td:first-child{text-align:left}th{color:#485b6a;background:#f4f7f9}
tr.win{background:#e4f5ee}tr.chosen{box-shadow:inset 4px 0 #2457c5}
tr:hover{background:#ecf1fe}b{color:#1752a3}em{color:#9a3412;font-style:normal}
@media(max-width:660px){summary span{float:none;display:block}}
</style>
<small>UNI3SIM　/　SERVEGEN V13　/　PD 分离</small>
<h1>哪些请求值得推迟一个 Prefill 批次？</h1>
<p>展开客户与负载，查看同一决策时刻的原生仿真分支。每批 12 条请求，P 短输入优先，D 按到达顺序。
以全部放行为基准，时间和活跃期输出吞吐均为相对变化。回报与吞吐越高越好，延迟越低越好。</p>
<p>浅绿色标记事后最优，<b>蓝色标记 Full（任意子集）和 Width（只选人数）的选择</b>。<em>越界</em>表示 P99 增加超过 1% 或吞吐下降超过 1%。
候选按到达顺序编号，D 池状态依次为运行、等待、预留的数量和交接是否阻塞。</p>
"""


def write(records, models, actor, path: Path):
    page = [HEADER]
    for n, r in enumerate(sorted(records, key=lambda r: (r["level"], r["client"]))):
        obs = r["obs"]
        o = r["outcomes"]
        best = max(o, key=lambda k: round(o[k]["gain"], 10))
        pick = actor.select(obs, r["profile"], models["full"]) if obs else ()
        width = actor.select(obs, r["profile"], models["width"]) if obs else ()
        title = f"客户 {r['client']}　{'高' if r['level'] == 'high' else '低'}强度"
        page.append(
            f"<details {'open' if not n else ''}><summary>{title}<span>上限 {o[best]['gain']:+.5f}　Full {o[pick]['gain']:+.5f}　Width {o[width]['gain']:+.5f}</span></summary><section>"
        )
        if obs:
            d = obs["pressure"]
            candidates = "　".join(
                f"{chr(65 + i)} · {x} token / {w * 1000:.2f} ms"
                for i, (x, w) in enumerate(zip(obs["prompt"], obs["wait"], strict=True))
            )
            page.append(
                f"<p>候选输入量与已等待时间　{candidates}<br>D 池　{4 * d[0]:g} / {4 * d[1]:g} / {4 * d[2]:g} / {'是' if d[3] else '否'}</p>"
            )
        else:
            page.append("<p>本批没有出现三个以上候选，沿用基线。</p>")
        page.append(
            "<table><thead><tr><th>本步延后</th><th>Δ回报</th><th>E2E</th><th>P99</th><th>活跃 TPS</th><th>TTFT</th><th>TPOT</th><th>选择与约束</th></tr></thead><tbody>"
        )
        for k in sorted(o, key=lambda k: -o[k]["gain"]):
            s = o[k]
            tag = ("win " if best == k else "") + (
                "chosen" if pick == k or width == k else ""
            )
            label = " + ".join(chr(65 + i) for i in k) or "全部放行"
            marks = (
                ("<b>Full</b> " if pick == k else "")
                + ("<b>Width</b> " if width == k else "")
                + ("最优 " if best == k else "")
                + ("" if s["safe"] else "<em>越界</em>")
            )
            page.append(f'<tr class="{tag}"><td>{label}</td><td>{s["gain"]:+.5f}</td>')
            for m in ("e2e", "p99", "out_tps", "ttft", "tpot"):
                page.append(f"<td>{s[m + '_pct']:+.2f}%</td>")
            page.append(f"<td>{marks}</td></tr>")
        page.append("</tbody></table></section></details>")
    page.append("</html>")
    path.write_text("\n".join(page), encoding="utf-8")
