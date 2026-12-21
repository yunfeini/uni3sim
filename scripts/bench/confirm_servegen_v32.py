"""Frozen post-ablation confirmation on new ServeGen draws."""

import train_servegen_v32 as t

root = t.root / "confirmation"


def main():
    final = t.restore("final")
    prior = t.old.restore("final")

    def guarded(w):
        actor = t.export(final, w)
        actor["decode"]["protect_skipped"] = True
        return actor

    methods = {"UB": None, "V30": lambda w: t.old.export(prior, w), "Guard": guarded}
    data = t.run.prev.generate("fresh", seed_base=320000, destination=root)
    t.sim.rollout("fresh", methods, data=data, destination=root)
    t.old.collect("fresh", methods, root)


if __name__ == "__main__":
    main()
