"""Enumerate the actual empty, stop, and extend branches with rational masses.

The conditional laws may vary at every node, including off-path nodes.
The test does not use the renewal implementation or a stochastic sampler.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod
from pathlib import Path

from scripts.exact_audit import laws, race_joint

V = 3
ROOT = Path(__file__).resolve().parents[1]


@cache
def gate(p, q, s, h, m):
    """Enumerate a list of tickets including the empty outcome and misses."""
    head = sorted(range(V), key=lambda i: (-p[i], i))[:h]
    excess = {i: max(F(0), s * p[i] - q[i]) for i in range(V)}
    tail = sum(p[i] for i in range(V) if i not in head)
    den = 1 - s + sum(excess[i] for i in head) + s * tail
    if not den or not m:
        return F(1), {}
    single = {(): (1 - s) / den}
    for i in range(V):
        if i in head:
            single[(i,)] = excess[i] / den
        elif p[i] and s:
            single[(i,)] = s * p[i] / den * (1 - min(F(1), q[i] / (p[i] * s)))
    miss = 1 - sum(single.values())
    available = defaultdict(F)
    left = F(1)
    for _ in range(m):
        for action, w in single.items():
            available[action] += left * w
        left *= miss
    assert sum(available.values()) + left == 1
    return left, dict(available)


def check_tree(data, depth, schedule):
    @cache
    def race(path):
        return race_joint(*data[path])

    @cache
    def outcomes(path, s):
        if not s:
            return {(): F(1)}
        p, q = data[path]
        j = len(path)
        if j == depth:
            return {(): 1 - s, **{(i,): s * p[i] for i in range(V)}}
        f, tickets = gate(p, q, s, *schedule[j])
        out = defaultdict(F)
        for x in range(V):
            if not q[x]:
                continue
            prefix = path + (x,)
            if f:
                for z, a in enumerate(race(path)[x]):
                    if not a:
                        continue
                    if x == z:
                        for suffix, b in outcomes(prefix, s).items():
                            out[(x,) + suffix if suffix else ()] += f * a * b
                    else:
                        out[(z,)] += f * a * s
                        out[()] += f * a * (1 - s)
            if tickets:
                child = min(F(1), s * p[x] / q[x])
                for suffix, b in outcomes(prefix, child).items():
                    if suffix:
                        out[(x,) + suffix] += q[x] * b * (1 - f)
                    else:
                        for repair, a in tickets.items():
                            assert repair != (x,) or not a * b
                            out[repair] += q[x] * b * a
        assert sum(out.values()) == 1 and out[()] == 1 - s
        return dict(out)

    @cache
    def survive(path, s, labels):
        if not labels:
            return F(1)
        x = labels[0]
        p, q = data[path]
        if not q[x]:
            return F(0)
        prefix = path + (x,)
        h, m = schedule[len(path)]
        f, _ = gate(p, q, s, h, m)
        child = min(F(1), s * p[x] / q[x])
        g = race(path)[x][x] / p[x]
        return f * g * survive(prefix, s, labels[1:]) + (1 - f) * min(
            F(1), q[x] / (s * p[x])
        ) * survive(prefix, child, labels[1:])

    result = outcomes((), F(1))
    # Every accepted prefix is followed by a bonus or a correction. Its
    # conditional probability can be recovered by summing strictly longer outputs.
    accepted = defaultdict(F)
    for emitted, mass in result.items():
        for k in range(len(emitted)):
            accepted[emitted[:k]] += mass
    checked = 0
    for seq in product(range(V), repeat=depth + 1):
        rates = [data[seq[:j]][0][x] for j, x in enumerate(seq)]
        expected = prod(rates)
        actual = sum(
            result.get(seq[:k], F(0)) * prod(rates[k:]) for k in range(1, depth + 2)
        )
        assert actual == expected
        if not expected:
            continue
        ceiling = F(1)
        ratio = F(1)
        for k in range(1, depth + 1):
            ids = seq[:k]
            ratio *= data[ids[:-1]][1][ids[-1]] / rates[k - 1]
            ceiling = min(ceiling, ratio)
            pred = survive((), F(1), ids)
            assert 0 <= pred <= ceiling and prod(rates[:k]) * pred == accepted[ids]
            checked += 1
    return checked


def audit(n, depth=4, grid=7):
    gen = random.Random(717420)
    choices = list(laws(grid))
    cases = 0
    schedules = [
        [(0, 1)] * depth,
        [(1, 2)] * depth,
        [(1, 2), (2, 1), (0, 3), (1, 1)][:depth],
        [(0, 1), (0, 1), (0, 0), (0, 0)][:depth],
    ]
    for _ in range(n):
        tree = {
            path: (gen.choice(choices), gen.choice(choices))
            for k in range(depth + 1)
            for path in product(range(V), repeat=k)
        }
        for sched in schedules:
            cases += check_tree(tree, depth, sched)
    return {
        "trees": n,
        "seed": 717420,
        "grid": grid,
        "depth": depth,
        "alphabet": V,
        "schedules": schedules,
        "path_registrations": n * len(schedules) * V ** (depth + 1),
        "positive_path_slot_checks": cases,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trees", type=int, default=256)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    r = audit(args.trees)
    print(r)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(r, indent=2) + "\n")
