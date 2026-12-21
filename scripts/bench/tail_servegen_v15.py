"""Integrate the derivative of pooled request P99 along paired latency changes."""

from itertools import pairwise

import numpy as np
import teacher_servegen_v15 as teacher

audit = teacher.old.audit


def weights(base, delta):
    """Track both interpolated order statistics, including changes of identity."""
    base = np.asarray(base, dtype=float)
    delta = np.asarray(delta, dtype=float)
    i, j = np.triu_indices(len(base), 1)
    different = delta[i] != delta[j]
    i, j = i[different], j[different]
    cross = (base[j] - base[i]) / (delta[i] - delta[j])
    cuts = np.unique(np.r_[0, cross[(cross > 0) & (cross < 1)], 1])
    rank = 0.99 * (len(base) - 1)
    lo, hi = int(rank), int(np.ceil(rank))
    frac = rank - lo
    result = np.zeros(len(base))
    for a, b in pairwise(cuts):
        row = base + delta * ((a + b) / 2)
        ids = np.argsort(row, kind="stable")
        result[ids[lo]] += (1 - frac) * (b - a)
        result[ids[hi]] += frac * (b - a)
    if (
        abs(
            result @ delta - (np.percentile(base + delta, 99) - np.percentile(base, 99))
        )
        > 1e-9
    ):
        raise ValueError("inconsistent P99 attribution")
    return result


def pooled(groups, control, actions, ids):
    pairs = []
    roles = []
    for j in ids:
        b = control[j]
        idx, n = actions[j]
        roles.extend(
            teacher.membership(b, teacher.t.events(b)[idx], n)
            if n
            else ["unchanged"] * len(b)
        )
        pairs.extend(zip(groups[j], b, strict=True))
    base = [r["e2e"] for p, r in pairs]
    delta = np.array([p["e2e"] - r["e2e"] for p, r in pairs])
    w = weights(base, delta)
    changes = {
        k: 1000 * float(w @ [p[k] - r[k] for p, r in pairs]) for k in audit.STAGES
    }
    if abs(sum(changes.values()) - 1000 * w @ delta) > 1e-5:
        raise ValueError("non-additive P99 path stages")
    classes = {
        k: 1000 * float(w @ (delta * (np.array(roles) == k)))
        for k in ("admitted", "deferred", "following", "prior", "unchanged")
    }
    return dict(p99_ms=1000 * float(w @ delta), **changes, **classes)
