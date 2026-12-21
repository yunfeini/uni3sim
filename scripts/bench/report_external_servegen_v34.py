"""Audit frozen model exports and paired streams, tabulate equal-weight changes."""
import json
import hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import external_servegen_v34 as ex
from src.serving.schedule.policy import neural_rank as rank

root = ex.root
metrics = [k + "_pct" for k in ex.old.keys]


def report():
    folder = root / ex.split
    sha = hashlib.sha256((ex.v.root / "final.json").read_bytes()).hexdigest()
    assert sha == json.loads((root / "checkpoint.json").read_text())["sha256"]
    model = ex.v.t.restore("final", ex.v.root)
    records = []
    assert len(list(folder.rglob("*.costs.json"))) == 189
    for w in json.loads((folder / "inputs.json").read_text()):
        _, _, reference = ex.old.read(w, "UB", root)
        for m in ("V34", "Gate"):
            actor = ex.v.t.export(model, w)
            if m == "Gate":
                actor["prefill"]["admission34"] = True
            assert actor == json.loads((folder / m / (w["name"] + ".json")).read_text())
            paths, events, digest = ex.old.read(w, m, root)
            assert digest == reference and len(paths) == 144
            for e in events:
                cfg = rank.role_config({"model": actor}, e["role"])
                rank.verify(e, cfg, rank.generator(cfg))
            records.append(dict(name=w["name"], method=m, opportunities=len(events),
                                throttled=sum(bool(e.get("admission34")) for e in events)))
    ex.sim.write(root / "audit.csv", records)
    df = pd.read_csv(root / "test_cells.csv")
    assert len(df) == 81 and df.groupby("name").method.nunique().eq(3).all()
    d = df[df.method != "UB"].copy()
    d["risk"] = (d.p99_pct > 1) | (d.out_tps_pct < -1)
    d["changed"] = d[metrics].abs().max(axis=1) > 1e-6
    d["wins"] = d.e2e_pct < -1e-6
    rows = []
    for col in ("client", "rho", "q", "all"):
        for (key, method), g in d.assign(all="all").groupby([col, "method"]):
            rows.append(dict(group=col, value=key, method=method, n=len(g),
                             **g[metrics].mean().to_dict(), risk=g.risk.sum(),
                             changed=g.changed.sum(), wins=g.wins.sum(),
                             worst_p99=g.p99_pct.max()))
    ex.sim.write(root / "summary.csv", rows)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for row, m in enumerate(("V34", "Gate")):
        for ax, metric in zip(axes[row], ("e2e_pct", "p99_pct", "out_tps_pct"), strict=True):
            a = d[d.method == m].pivot_table(index="client", columns="rho", values=metric)
            lim = max(0.01, d.groupby(["method","client","rho"])[metric].mean().abs().max())
            ax.imshow(a, cmap="RdBu" if metric=="out_tps_pct" else "RdBu_r",
                      vmin=-lim, vmax=lim, aspect="auto")
            for i in range(3):
                for j in range(3):
                    val = a.iloc[i,j]
                    ax.text(j,i,f"{val:+.2f}",ha="center",va="center",
                            color="white" if abs(val)>0.55*lim else "black")
            ax.set_xticks(range(3), ["Low","Medium","High"])
            ax.set_yticks(range(3), [s.split("_")[0] for s in a.index])
            ax.set_title(m + " / " + metric.split("_pct")[0])
    fig.suptitle("Paired change vs UniBoost (%)   |   Blue indicates improvement   |   K=4")
    fig.savefig(root / "external.png", dpi=150)
    print("AUDITED")


if __name__ == "__main__":
    report()
