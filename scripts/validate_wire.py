"""Independent finite-state check of complete wire exchanges against an exact tree."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from src.blocks import NARROW, WIDE
from src.histogram import capacity, retained
from src.joint import Block
from src.protocol import Outcome, Protocol, put_id
from src.race import rng_for

ROOT = Path(__file__).resolve().parents[1]
V = 128
L = 4
N = 3
MASS = 20
PROFILES = {
    "marked": Protocol(block=L, widths=(3,), total=MASS),
    "count": Protocol(block=L, widths=(1, 1), total=MASS, histogram=True),
    "feedback": Protocol(block=L, widths=(2,), total=MASS, feedback=True),
}


BLOCKS = {
    "joint_marked": Block(WIDE, False, MASS),
    "joint_count": Block(NARROW, True, MASS),
}


def laws(last, state):
    # The labels with nonzero probability depend on the committed history.
    # In state 1 one label never occurs in the draft.
    p = np.zeros(V, dtype=np.uint32)
    q = np.zeros_like(p)
    p[:3] = np.roll([9, 6, 5], last)
    q[:3] = np.roll([2, 11, 7] if state == 0 else [0, 4, 16], last)
    return p, q


LAWS = {(x, s): laws(x, s) for s in range(2) for x in range(3)}


def reference():
    # Complete enumeration of target paths. Conditional calls for the two
    # non-learning modes come from recursion on the path, not protocol code.
    paths = np.zeros(3**N)
    for path in product(range(3), repeat=N):
        prob = 1.0
        for j, y in enumerate(path):
            p, _ = LAWS[(path[j - 1] if j else 0, 0)]
            prob *= p[y] / MASS
        paths[np.ravel_multi_index(path, (3,) * N)] = prob
    assert abs(paths.sum() - 1.0) < 1e-12
    return paths


def expected_calls(name):
    # Width three chooses the first target label and two tail probes.
    # The count method uses two equal one-unit slots with no head.
    algo = PROFILES[name]
    p, q = LAWS[(0, 0)]
    a = sum(min(u, v) for u, v in zip(p.tolist(), q.tolist(), strict=True)) / MASS
    g = w = 0.0
    for i in range(3):
        if not q[i]:
            continue
        z = sum(max(p[j] / p[i], q[j] / q[i]) for j in range(3))
        g += 1.0 / z
        alpha = min(1.0, p[i] / q[i])
        w += (1.0 - (1.0 - alpha) ** (q[i] / MASS * z)) / z
    if name == "marked":
        f = ((a - 2 / MASS) / (1.0 - 2 / MASS)) ** 2
    else:
        f = sum(v * a**i for i, v in enumerate(retained(capacity(V, 6))))
    d = a - (a - g) * f

    @cache
    def cost(n, j, left):
        if not n:
            return 0.0
        pay = float(j == 0)
        if j == L:
            return cost(n - 1, 0, len(algo.widths))
        hit = d if left else g
        c = (1 - hit) * cost(n - 1, 0, len(algo.widths))
        if left:
            c += w * cost(n - 1, j + 1, left) + (d - w) * cost(n - 1, j + 1, left - 1)
        else:
            c += hit * cost(n - 1, j + 1, 0)
        return pay + c

    return float(cost(N, 0, len(algo.widths)))


def joint_calls(name):
    alg = BLOCKS[name]
    p, q = [v[:3].astype(np.float64) / MASS for v in LAWS[(0, 0)]]
    g = sum(1 / sum(max(p[j] / p[i], q[j] / q[i]) for j in range(3)) for i in range(3))

    def extend(s, j, k):
        if not k:
            return 1.0
        w = alg.widths[j]
        overlap = np.minimum(s * p, q)
        # Marked width three chooses H={0}. The compact packet uses width one.
        h = int(w == 3)
        common = sum(overlap[:h])
        rho = (sum(overlap) - common) / (1 - common)
        if not w:
            f = 1.0
        elif alg.compact:
            f = sum(v * rho**i for i, v in enumerate(retained(capacity(V, 6))))
        else:
            f = rho ** (w - h)
        opt = sum(
            overlap[i] / s * extend(min(1, s * p[i] / q[i]), j + 1, k - 1)
            for i in range(3)
        )
        return f * g * extend(s, j + 1, k - 1) + (1 - f) * opt

    surv = [extend(1.0, 0, j) for j in range(L + 1)]
    cost = [0.0]
    for n in range(1, N + 1):
        cost.append(
            1
            + sum((surv[j] - surv[j + 1]) * cost[n - j - 1] for j in range(min(n, L)))
            + (surv[-1] * cost[n - L - 1] if n > L else 0.0)
        )
    return float(cost[-1])


def job(args):
    name, start, stop = args
    alg = PROFILES.get(name, Protocol(total=MASS))
    r = rng_for(893222, 91, start)
    hist = np.zeros(3**N, dtype=np.int64)
    calls = switched = m2 = peak = 0
    for _ in range(start, stop):
        path = []
        prev = None
        rounds = state = 0
        while len(path) < N:
            pub, ser, client = [int.from_bytes(r.bytes(16), "little") for _ in range(3)]
            last = path[-1] if path else 0
            qs, ps, xs = [], [], []
            for j in range(L):
                p, q = LAWS[(last, state)]
                qs.append(q)
                ps.append(p)
                last = alg.proposal(q, pub, j)
                xs.append(last)
            ps.append(LAWS[(last, state)][0])
            if name in BLOCKS:
                packet = BLOCKS[name]
                buf = (prev or Outcome(0, 0)).sync() + b"".join(map(put_id, xs))
                msg = packet.reply(ps, xs, pub, ser)
                peak = max(peak, len(buf) + len(msg))
                assert peak <= packet.maximum
                prev = packet.resolve(qs, xs, msg, pub, client)
            else:
                buf = alg.request(qs, xs, prev)
                msg = alg.reply(ps, buf, pub, ser)
                peak = max(peak, len(buf) + len(msg))
                assert peak <= alg.maximum
                prev = alg.resolve(qs, xs, msg, client, pub)
            path.extend(prev.emitted(xs))
            rounds += 1
            if alg.feedback:
                state = int(sum(alg.comparisons(msg, prev)) % 2)
                switched += int(len(path) < N and state == 1)
        hist[np.ravel_multi_index(tuple(path[:N]), (3,) * N)] += 1
        calls += rounds
        m2 += rounds**2
    return hist, calls, m2, switched, peak


def audit(n, workers, joint=False):
    ref = reference()
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        chunks = [(k, min(n, k + 1000)) for k in range(0, n, 1000)]
        for name in BLOCKS if joint else PROFILES:
            stats = list(pool.map(job, [(name, i, j) for i, j in chunks]))
            bins, calls, m2, changed, peaks = zip(*stats, strict=True)
            hist = np.stack(bins).sum(0)
            assert hist.sum() == n
            diff = hist / n - ref
            z = np.abs(diff) / np.sqrt(ref * (1 - ref) / n)
            rec = {
                "paths": int(n),
                "max_payload": max(peaks),
                "max_standardized_cell": float(z.max()),
                "empirical_tv": float(0.5 * np.abs(diff).sum()),
                "counts": hist.tolist(),
                "calls": sum(calls) / n,
                "changes": sum(changed),
            }
            if name != "feedback":
                c = joint_calls(name) if joint else expected_calls(name)
                rec["prediction"] = c
                se = math.sqrt((sum(m2) / n - rec["calls"] ** 2) / (n - 1))
                rec["calls_se"] = se
                rec["calls_z"] = (rec["calls"] - c) / se
            else:
                assert sum(changed) > 0
            out[name] = rec
            print(name, {k: v for k, v in rec.items() if k != "counts"}, flush=True)
    return {"positions": N, "reference": ref.tolist(), "checks": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    result = audit(args.paths, args.workers, args.joint)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
