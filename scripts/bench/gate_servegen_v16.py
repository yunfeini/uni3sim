"""A binary action gate. Rejection means always admit for the rest of this cohort."""

import json

import numpy as np
import report_servegen_v15 as prev
import teacher_servegen_v16 as teacher
import torch
import torch.nn.functional as F

from src.serving.schedule.policy import delay_actor as actor

old, exp = teacher.old, teacher.exp


def examples(a, coef):
    d = json.loads((a.root / "training.json").read_text())
    for r in d["trees"]:
        for event in r["events"]:
            x = actor.features(event["obs"], d["profiles"][str(r["client"])], coef)
            for n, label in enumerate(event["labels"], 1):
                yield (
                    x[n],
                    old.utility(label["effect"]),
                    1 / (len(r["events"]) * len(event["labels"])),
                )


def archived(a, coef):
    previous = teacher.v15.previous(a)
    for c, w in old.live.additional(previous).items():
        if w["split"] != "online":
            continue
        ref = old.long_run(previous, c, w, "SA")
        profile = old.live.policy(previous, c, "rollout")["profile"]
        for j, g, states, (k, n), _ in old.paired(previous, c, w, "rollout", ref):
            if not n:
                continue
            b = ref[0][j]
            members = old.t.events(b)[k]
            state = {**states[k], **prev.teacher.snapshot(b, members)}
            prev.check(state, b, members)
            x = actor.features(state, profile, coef)[n]
            effect = old.effects({old.t.WAIT: b, (k, n): g})[k, n]
            yield x, old.utility(effect), 1.0


def decide(offers, gate):
    # Only the first contested event is scored. Later behavior is unknown
    # after acceptance, and rejection follows the observed SA path.
    for _, choices in offers:
        values = actor.scores(choices[0][2], gate)
        name, n, _ = max(choices, key=lambda item: values[item[1]])
        return name if values[n] > 0 else "SA"
    return "SA"


def binary_objective(z, prior, reward):
    # Both feedback arms observed, so sum over Bernoulli actions exactly.
    prob = z.sigmoid()
    kl = F.binary_cross_entropy_with_logits(
        z, prior.sigmoid()
    ) - F.binary_cross_entropy_with_logits(prior, prior.sigmoid())
    return (prob * reward).mean(), kl


def train(a):
    coef = json.loads((a.root / "delay.json").read_text())["coef"]
    policy = list(examples(a, coef))
    rollout = list(archived(a, coef))
    print(len(policy), len(rollout), flush=True)
    raw = np.asarray([x for x, _, _ in policy])
    center = raw.mean(axis=0)
    scale = raw.std(axis=0).clip(0.05)

    def tensor(data):
        x, reward, w = zip(*data, strict=True)
        return (
            torch.from_numpy(np.clip((np.array(x) - center) / scale, -4, 4)),
            torch.tensor(reward, dtype=torch.float64).div(0.02).clamp(-6, 6),
            torch.tensor(w, dtype=torch.float64),
        )

    x, y, w = tensor(policy)
    torch.manual_seed(1601)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
    ).double()

    def save(name):
        obj = {
            "stage": "binary",
            "coef": coef,
            "center": center.tolist(),
            "scale": scale.tolist(),
            "w1": net[0].weight.T.tolist(),
            "b1": net[0].bias.tolist(),
            "w2": net[2].weight.T.tolist(),
            "b2": net[2].bias.tolist(),
        }
        np.testing.assert_allclose(
            actor.scores(raw, obj), net(x).detach().numpy().ravel(), atol=1e-10
        )
        exp.cal.pin(a.root / (name + ".json"), obj)

    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.05)
    for _ in range(60):
        z = net(x).flatten()
        # Utility magnitude weights costly false accepts and false rejects.
        loss = (w * y.abs() * F.softplus(-z * y.sign())).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    save("gate_pre")
    obs, reward, _ = tensor(rollout)
    prior = net(obs).detach().flatten()
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    steps = []
    for step in range(12):
        gain, kl = binary_objective(net(obs).flatten(), prior, reward)
        opt.zero_grad()
        (-gain + 0.25 * kl).backward()
        backup = [p.detach().clone() for p in net.parameters()]
        opt.step()
        with torch.no_grad():
            gain, kl = binary_objective(net(obs).flatten(), prior, reward)
            steps.append(
                {
                    "step": step + 1,
                    "expected": 0.02 * gain.item(),
                    "kl": kl.item(),
                    "accepted": kl.item() <= 0.02,
                }
            )
            if kl.item() > 0.02:
                for p, v in zip(net.parameters(), backup, strict=True):
                    p.copy_(v)
                break
    exp.cal.write(a.root / "binary_pg.csv", steps)
    save("gate_pg")


if __name__ == "__main__":
    train(teacher.options())
