"""Native matched-slot pilot. Only use frozen policies."""

from concurrent.futures import ThreadPoolExecutor

import sweep_pd_queues as run


def pilot():
    trials = [
        (key, job)
        for k in run.LIMITS
        for key, job in run.jobs(k)
        if key[1].startswith(f"burstgpt2_full_q{8 // k}_")
        and key[1].endswith("_medium")
        and key[2] in ("fcfs", "V28", "V29", "uniboost")
    ]
    assert len(trials) == 28
    with ThreadPoolExecutor(28) as pool:
        pending = [(key, pool.submit(run.rr.run_lane, *job)) for key, job in trials]
        for key, f in pending:
            print(key, f.result()["status"], flush=True)


if __name__ == "__main__":
    pilot()

    from report_pd_queues import collect

    collect(pilot=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(run.ROOT / "pilot_cells.csv").query("period=='test'").copy()
    df["pair"] = "Q" + df.queues.astype(str) + " / K" + df.limit.astype(str)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, key, title in zip(
        axes,
        ["e2e_mean_ms", "e2e_p99_ms", "wall_tps"],
        ["Mean E2E (ms)", "P99 E2E (ms)", "Output tokens/s"],
        strict=True,
    ):
        data = df.pivot(index="pair", columns="method", values=key)[
            ["fcfs", "uniboost", "V28", "V29"]
        ]
        data.columns = ["FCFS", "UniBoost", "V28", "V29"]
        data.plot.bar(
            ax=ax,
            color=["#8193af", "#194265", "#ed9546", "#04938b"],
            rot=0,
            legend=False,
            width=0.8,
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
    )
    fig.suptitle(
        "BurstGPT2    /    8 slots per stage    /    2,560 offered output tokens/s    /    120 measured requests",
        fontsize=15,
    )
    fig.subplots_adjust(top=0.8, bottom=0.18, wspace=0.25)
    fig.savefig(run.ROOT / "pilot.png", dpi=150)
