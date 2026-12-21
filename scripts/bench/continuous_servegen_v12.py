"""Native ServeGen renewal traces without periodic resets or engineered bursts."""

from concurrent.futures import ThreadPoolExecutor, as_completed

import audit_servegen_v12 as audit
import numpy as np
import servegen_v12 as exp

CLIENTS = (111, 158, 92)
COUNT = 300


def continuous(w):
    from servegen import construct

    source, _ = exp.sg.window(w["model"], w["client"], w["timestamp"])
    rng = np.random.RandomState(w["seed"] + 5000000)
    gaps = construct._sample_iats(source, COUNT / source.window_size, rng)
    pairs = construct._sample_data_batch(source, COUNT, rng)
    times = np.cumsum(gaps)
    times = (times - times[0]) * exp.WINDOWS * exp.PERIOD / source.window_size
    return [
        {
            "request_id": f"sg_renew_{w['client']}_{j:03d}",
            "arrival_s": round(float(t), 6),
            "input_tokens": int(r["input_tokens"]),
            "output_tokens": int(r["output_tokens"]),
        }
        for j, (r, t) in enumerate(zip(pairs, times, strict=True))
    ]


def run(a):
    data = exp.prepare(a)
    streams = {c: continuous(data[c]) for c in CLIENTS}
    root = a.root / "continuous"
    exp.cal.pin(root / "renewal_streams.json", streams)
    memory, _ = exp.rr.grid._derive_pd_memory_policy(
        exp.rr.BENCH / "configs/qwen3-4b-k4.json", root
    )
    jobs = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for c, rows in streams.items():
            name = f"sg_renew_{c}"
            trace = exp.rr.lane_trace(root, name, rows, 1.0)
            for m in (*exp.METHODS, "U0"):
                jobs[
                    pool.submit(
                        exp.run_one, root, memory, trace, name, m, exp.config(a, m)
                    )
                ] = (name, m)
        for job in as_completed(jobs):
            print(jobs[job], job.result()["status"], flush=True)
    scores = []
    gamma = []
    for c, rows in streams.items():
        name = f"sg_renew_{c}"
        signatures = set()
        for m in (*exp.METHODS, "U0"):
            groups, pools, sig = audit.read(
                root, name, m, rows, exp.config(a, m), continuous=True
            )
            signatures.add(sig)
            if m in ("UB", "U0"):
                gamma.extend(audit.gamma_rows(c, m, pools, continuous=True))
            subset = [p for p in groups[0] if p["arrival"] >= exp.WARM * exp.PERIOD]
            result = audit.score([subset])
            result["wall_tps"] = sum(p["y"] for p in subset) / (
                (exp.WINDOWS - exp.WARM) * exp.PERIOD
            )
            scores.append(dict(client=c, method=m, **result))
        if len(signatures) != 1:
            raise ValueError("unpaired streams")
    exp.cal.write(root / "steady.csv", scores)
    exp.cal.write(root / "gamma.csv", gamma)


if __name__ == "__main__":
    run(exp.options())
