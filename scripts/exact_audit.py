"""Finite rational audits independent of both GPU statistics and wire code.

Compute each entry of the shared-race joint distribution by integrating between
adjacent likelihood ratios. Enumerate the first-success law as a finite recursion.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from itertools import pairwise, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def laws(n):
    for i in range(n + 1):
        for j in range(n - i + 1):
            yield tuple(F(t, n) for t in (i, j, n - i - j))


def race_joint(p, q):
    # For i != j integrate q_i p_j / B(r)^2 over [q_j/p_j, q_i/p_i].
    # B(r)=sum_v max(q_v,r p_v). Every segment is affine.
    def b(r):
        return sum(max(y, x * r) for x, y in zip(p, q, strict=True))

    knots = sorted({y / x for x, y in zip(p, q, strict=True) if x})
    B = {t: b(t) for t in knots}

    def entry(i, j):
        if q[i] == 0 or p[j] == 0:
            return F(0)
        if i == j:
            return q[i] / B[q[i] / p[i]]
        lo = q[j] / p[j]
        if p[i] and q[i] / p[i] <= lo:
            return F(0)
        points = [x for x in knots if x >= lo and (not p[i] or x <= q[i] / p[i])]
        total = sum(
            ((y - x) / B[x] / B[y] for x, y in pairwise(points)),
            F(0),
        )
        if not p[i]:
            total += 1 / B[points[-1]]
        return p[j] * q[i] * total

    return [[entry(i, j) for j in range(len(p))] for i in range(len(q))]


def check(joint, p, q):
    assert list(map(sum, joint)) == list(q)
    assert list(map(sum, zip(*joint, strict=True))) == list(p)
    assert min(min(row) for row in joint) >= 0


def audit_pair(p, q, ms):
    n = len(p)
    common = [min(x, y) for x, y in zip(p, q, strict=True)]
    excess = [p[i] - common[i] for i in range(n)]
    deficit = [q[i] - common[i] for i in range(n)]
    a = sum(common)
    delta = 1 - a
    base = race_joint(p, q)
    check(base, p, q)
    assert all(base[i][i] >= common[i] / (1 + delta) for i in range(n))
    count = 0
    for h in range(n):
        ids = sorted(range(n), key=lambda i: (-p[i], i))[:h]
        c = sum(common[i] for i in range(n) if i not in ids)
        t = sum(p[i] for i in range(n) if i not in ids)
        d = sum(excess[i] for i in ids)
        assert c + delta == t + d
        probes = [F(0)] * n
        misses = [F(0)] * n
        for i in range(n):
            if i in ids:
                if d:
                    probes[i] = d / (t + d) * excess[i] / d
            elif p[i] > 0:
                probes[i] = t / (t + d) * p[i] / t * (1 - min(1, q[i] / p[i]))
                misses[i] = t / (t + d) * p[i] / t * min(1, q[i] / p[i])
        hit = [F(0)] * n
        f = F(1)
        for m in range(1, ms + 1):
            for i in range(n):
                hit[i] += f * probes[i]
            f *= sum(misses) if t + d else 1
            assert sum(hit) + f == 1
            if delta:
                assert all(hit[i] == (1 - f) * excess[i] / delta for i in range(n))
            joint = [
                [
                    f * base[i][j]
                    + (1 - f) * common[i] * (i == j)
                    + deficit[i] * hit[j]
                    for j in range(n)
                ]
                for i in range(n)
            ]
            check(joint, p, q)
            gap = a - sum(joint[i][i] for i in range(n))
            assert 0 <= gap <= a * delta * f / (1 + delta)
            if h == 0:
                assert gap <= delta * a ** (m + 1) / (1 + delta)
            if t + d:
                assert gap <= t * F((m - 1) ** (m - 1), m**m)
            # Independent balanced list. A rejected proposal gets the first hit,
            # or the first tail-common candidate when every probe misses.
            # A tail-common proposal flips only on hit, miss, ..., miss.
            r = sum(misses)
            comp = sum(probes) * r ** (m - 1)
            blind = []
            for i in range(n):
                loss = common[i] * comp if i not in ids else F(0)
                row = []
                for j in range(n):
                    forced = deficit[i] * (hit[j] + misses[j] * r ** (m - 1))
                    flip = (
                        common[i] * probes[j] * r ** (m - 1) if i not in ids else F(0)
                    )
                    row.append((common[i] - loss) * (i == j) + forced + flip)
                blind.append(row)
            check(blind, p, q)
            for i in range(n):
                expected = common[i]
                if i not in ids and delta:
                    expected *= 1 - comp * (1 - abs(p[i] - q[i]) / delta)
                assert blind[i][i] == expected
            count += 1
    return count


def witness():
    p = (F(1, 2), F(1, 2), F(0))
    q = (F(1, 2), F(0), F(1, 2))
    base = race_joint(p, q)
    # If probes are run only on a rejection and the coupled target is substituted
    # on exhaustion, X=2 sends excess mass to the shared label 0.
    assert base[2][0] == F(1, 6)
    for m in range(9):
        f = F(1, 2) ** m
        assert (
            sum(min(x, y) for x, y in zip(p, q, strict=True))
            - sum(base[i][i] for i in range(3))
        ) * f == F(1, 6) * f

    # Two latent environments have identical one-step joint (X,Y) laws at q=1/2.
    # Their expected directional slopes are opposite.
    def scenario(v):
        a = sum((w * min(z, F(1, 2)) for z, w in v))
        b = sum((w * min(1 - z, F(1, 2)) for z, w in v))
        slope = sum((w if z < F(1, 2) else -w for z, w in v))
        return (a, b), slope

    v = [(F(3, 8), F(2, 3)), (F(3, 4), F(1, 3))]
    x, g = scenario(v)
    y, h = scenario([(1 - z, w) for z, w in v])
    assert x == y == (F(5, 12), F(5, 12)) and g == -h == F(1, 3)
    return {
        "shared_substitution_bias_m1": "1/12",
        "independent_substitution_bias_m1": "1/8",
        "opposite_slopes": ["1/3", "-1/3"],
    }


def run(grid, ms):
    vectors = list(laws(grid))
    n = sum(audit_pair(p, q, ms) for p, q in product(vectors, repeat=2))
    return {
        "grid": grid,
        "vocabulary": 3,
        "max_probes": ms,
        "ordered_law_pairs": len(vectors) ** 2,
        "packet_settings_per_algorithm": n,
        "algorithms_checked": 2,
        "witnesses": witness(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=12)
    parser.add_argument("--probes", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = run(args.grid, args.probes)
    print(data)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2) + "\n")
