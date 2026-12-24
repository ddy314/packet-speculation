"""Exact checks for two distinct stopping criteria in full block verification.

Method A enumerates the proposal-path and acceptance coins of Algorithm 2
in Sun et al. (ICLR 2025), including its residual distribution. Method B
uses a mass envelope on emitted prefixes. Neither depends on replay code.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHABET = (0, 1)
HALF = F(1, 2)
BLOCK = 4


def rows(h, d):
    """All arguments are previous emitted symbols. Token A is index 0."""
    t = len(h) + 1
    p = q = HALF
    if t == 5:
        q = 1 - d
    if t == 6:
        p, q = 1 - d, (HALF if h[4] == 0 else d)
    if t == 9:
        p, q = 1 - d, d
    return (p, 1 - p), (q, 1 - q)


def transition(h, d, rule, direct):
    """An input-dependent verifier, with the same four-token proposal input.

    The second rule ignores the last proposal if the two row-one distributions
    are both uniform. In that case it uses the fourth target row as a bonus.
    Only row one is used in making this choice.
    """
    p, q = rows(h, d)
    l = BLOCK - int(rule == "short" and p[0] == q[0] == HALF)
    if direct:
        return enumerate_algorithm(h, d, l)
    return envelope(h, d, l)


def residual(h, d, s):
    p, q = rows(h, d)
    return tuple(max(0, s * x - z) for x, z in zip(p, q, strict=True))


def enumerate_algorithm(h, d, l):
    # Enumerate all length-four draft paths even when only three are tested.
    out = defaultdict(F)
    for x in product(ALPHABET, repeat=BLOCK):
        laws = [rows(h + x[:j], d) for j in range(BLOCK + 1)]
        w = prod(laws[j][1][i] for j, i in enumerate(x))
        if not w:
            continue
        s = [F(1)]
        for j, i in enumerate(x[:l]):
            p, q = laws[j]
            s.append(min(F(1), s[-1] * p[i] / q[i]))
        # The largest successful test wins. Sum the independent Bernoulli
        # outcomes of all tests strictly below that one to probability one.
        unclaimed = w
        for j in range(l, -1, -1):
            if not unclaimed:
                break
            if j == l:
                step = s[j]
                law = laws[j][0]
            else:
                law = residual(h + x[:j], d, s[j])
                mass = sum(law)
                den = mass + 1 - s[j]
                if not den:
                    raise AssertionError("Reached undefined h_i")
                step = mass / den
            piece = unclaimed * step
            if piece:
                for y, r in enumerate(law):
                    if r:
                        out[x[:j] + (y,)] += piece * r / sum(law)
            unclaimed -= piece
        assert unclaimed == 0
    assert sum(out.values()) == 1
    return dict(out)


def envelope(h, d, l):
    # B(x) is the probability of extending through x by matches.
    # B(x) p(y|x) - B(xy) is the probability of outputting xy and stopping.
    out = {}

    def visit(x, b, draft):
        p, q = rows(h + x, d)
        for i in ALPHABET:
            z = x + (i,)
            m = min(b * p[i], draft * q[i]) if len(x) < l else F(0)
            if b * p[i] > m:
                out[z] = b * p[i] - m
            if m:
                visit(z, m, draft * q[i])

    visit((), F(1), F(1))
    assert sum(out.values()) == 1
    return out


def distribution(rule, d):
    totals = defaultdict(F)
    for x, w in transition((), d, rule, True).items():
        assert transition(x, d, rule, True) == transition(x, d, rule, False)
        for y, a in transition(x, d, rule, True).items():
            totals[len(x) + len(y)] += w * a
    assert transition((), d, rule, True) == transition((), d, rule, False)
    assert sum(totals.values()) == 1
    return dict(sorted(totals.items()))


def calls(limit, d):
    """Call counts to a fixed horizon and a direct audit of the value identity."""

    @cache
    def solve(h, rule):
        if len(h) >= limit:
            return F(0)
        return 1 + sum(
            b * solve(h + x, rule) for x, b in transition(h, d, rule, False).items()
        )

    @cache
    def gain(h):
        if len(h) >= limit:
            return F(0)
        p, _ = rows(h, d)
        diff = solve(h, "full") - sum(p[i] * solve(h + (i,), "full") for i in ALPHABET)
        assert 0 <= diff <= 1
        return diff

    @cache
    def gap(h):
        if len(h) >= limit:
            return F(0)
        costs = {}
        for rule in ("short", "full"):
            outputs = transition(h, d, rule, False)
            costs[rule] = sum(
                b * sum(gain(h + x[:j]) for j in range(1, len(x)))
                for x, b in outputs.items()
            )
        nxt = transition(h, d, "short", False)
        extra = costs["full"] - costs["short"]
        assert extra >= 0
        total = extra + sum(b * gap(h + x) for x, b in nxt.items())
        assert total == solve(h, "short") - solve(h, "full")
        return total

    gap(())
    return {rule: solve((), rule) for rule in ("full", "short")}


def run(d):
    tables = {r: distribution(r, d) for r in ("full", "short")}
    mean = {r: sum(j * w for j, w in a.items()) for r, a in tables.items()}
    assert mean["short"] == 7 + d + 6 * d * d
    assert mean["full"] == F(27, 4) + F(23, 4) * d + F(3, 2) * d * d
    assert mean["short"] > mean["full"]
    # Up to position four the rows are identical and future laws do not
    # depend on their values. Hence every first-call policy has a value
    # bounded by the best of these five possible stopping lengths.
    cuts = {}
    for k in range(BLOCK + 1):
        cuts[k] = sum(
            b * (len(x) + sum(len(y) * a for y, a in envelope(x, d, BLOCK).items()))
            for x, b in envelope((), d, k).items()
        )
    assert max(cuts.values()) == mean["short"] == cuts[3]
    return {
        "d": d,
        "best_terminal_call_after_each_cut": cuts,
        "distribution": tables,
        "mean_tokens_after_two_calls": mean,
        "expected_calls": {n: calls(n, d) for n in range(3, 11)},
    }


if __name__ == "__main__":
    data = [run(d) for d in (F(0), F(1, 100), F(1, 32))]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/audit/iterations.json"
    )
    output = parser.parse_args().output
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(data, default=str, indent=2) + "\n")
    for a in data:
        print(a["d"], a["mean_tokens_after_two_calls"], a["expected_calls"][9])
