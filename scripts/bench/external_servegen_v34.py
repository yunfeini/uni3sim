"""Frozen V34 external replay. No optimizer, teacher or exploration."""
import os
import hashlib
import json
import train_servegen_v34 as v

sim, old = v.sim, v.old
start = int(os.environ.get("V34_START", "640"))
assert start >= 96
root = v.root / ("external" if start == 640 else f"external_{start}")
split = "test"


def cases():
    for ds in sim.grid.CAP:
        path = sim.rr.BENCH / "full_source_traces" / (ds + ".csv")
        rows, _ = sim.rr.grid._load_full_trace(path, 4096, 8192)
        history, test = rows[start-96:start], rows[start:start+144]
        assert len({r["request_id"] for r in history + test}) == 240
        profile = sim.rolling([[(r["input_tokens"], r["output_tokens"]) for r in history]], None)
        duration = test[-1]["arrival_s"] - test[0]["arrival_s"]
        tokens = sum(r["output_tokens"] for r in test)
        assert duration > 0
        for q in sim.grid.QUEUES:
            for load, rho in sim.grid.LOADS.items():
                target = sim.grid.offered(ds, q, 4, load)
                scale = duration * target / tokens
                yield dict(name=f"{ds}_q{q}_{load}", split=split, client=ds, q=q, k=4,
                           rho=rho, target=target, profile=profile,
                           rows=[dict(r, arrival_s=round((r["arrival_s"] - test[0]["arrival_s"]) / scale, 6))
                                 for r in test])


def main():
    data = list(cases())
    sim.pin(root / split / "inputs.json", data)
    checkpoint = v.root / "final.json"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    sim.pin(root / "checkpoint.json", {"sha256": digest})
    frozen = v.t.restore("final", v.root)
    def actor(w):
        return v.t.export(frozen, w)
    def gate(w):
        model = actor(w)
        model["prefill"]["admission34"] = True
        return model
    methods = {"UB": None, "V34": actor, "Gate": gate}
    sim.rollout(split, methods, data=data, destination=root)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    old.collect(split, methods, root)
    print("DONE")


if __name__ == "__main__":
    main()
