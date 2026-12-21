"""Aggregate two disjoint external windows, without tuning either policy."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2] / "experiment_logs/serving/policy_bench/servegen_v34"
folders = {640: root / "external", 1040: root / "external_1040"}
out = root / "external_combined"
out.mkdir(exist_ok=True)
assert len({(p / "checkpoint.json").read_bytes() for p in folders.values()}) == 1
seen = set()
parts = []
for start, p in folders.items():
    inputs = json.loads((p / "test/inputs.json").read_text())
    ids = {(w["client"], r["request_id"]) for w in inputs for r in w["rows"]}
    assert not ids & seen and len(ids) == 432
    seen.update(ids)
    cells = pd.read_csv(p / "test_cells.csv")
    audit = pd.read_csv(p / "audit.csv")
    assert len(cells) == 81 and len(audit) == 54
    parts.append(cells.merge(audit, on=["name", "method"], how="left", validate="1:1").assign(start=start))
df = pd.concat(parts, ignore_index=True)
df.to_csv(out / "cells.csv", index=False)
d = df[df.method != "UB"].copy()
keys = ["e2e_pct","p99_pct","ttft_pct","tpot_pct","out_tps_pct"]
d["risk"] = (d.p99_pct > 1) | (d.out_tps_pct < -1)
d["changed"] = d[keys].abs().max(axis=1)>1e-6
d["wins"] = d.e2e_pct < -1e-6
d["losses"] = d.e2e_pct > 1e-6
stats = []
for col in ("all","start","client","q","rho"):
    for (k,m), g in d.assign(all="all").groupby([col,"method"]):
        stats.append(dict(group=col,value=k,method=m,n=len(g),**g[keys].mean().to_dict(),
                          **g[["risk","changed","wins","losses","throttled"]].sum().to_dict(),
                          worst_e2e=g.e2e_pct.max(),worst_p99=g.p99_pct.max()))
pd.DataFrame(stats).to_csv(out / "summary.csv",index=False)
fig,axes = plt.subplots(2,3,figsize=(14,7),layout="constrained")
for ax, key, title in zip(axes.flat, keys+["risk"], ["Mean E2E","P99 E2E","TTFT","TPOT","Output throughput","Risk violations (count)"],strict=True):
    g = d.groupby(["client","method"])[key]
    vals = (g.sum() if key=="risk" else g.mean()).unstack()
    vals.index = ["Azure","BurstGPT2","BurstGPT3"]
    vals[["V34","Gate"]].plot.bar(ax=ax, rot=0, color=["#125670","#dd842c"],legend=False)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.axhline(0,color="#555",lw=.6)
    ax.spines[["top","right"]].set_visible(False)
axes[0,0].legend()
fig.suptitle("Frozen policies vs UniBoost   |   Relative change (%) across two windows   |   18 cases per trace")
fig.savefig(out / "comparison.png",dpi=155)
