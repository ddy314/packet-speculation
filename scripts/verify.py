"""Offline release checks, including a second implementation of call accounting.

The independent pass works backwards on the actual tokens without padding the
prompt dimension or calling the main occupancy/renewal recursions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import tables
from scripts.live_summary import caches, study
from scripts.report import (
    DATA,
    FULL,
    GRID,
    JOINT,
    LIVES,
    PAPER,
    PRIMARY,
    SHARED,
    SPARSE,
    STRESS,
    SUMMARY,
    TUNED,
    Data,
)
from src import histogram
from src.evaluation import load

CHECKS = DATA / "checksums.sha256"


def fingerprint():
    lines = []
    for path in sorted(DATA.rglob("*")):
        if not path.is_file() or path == CHECKS or SUMMARY in path.parents:
            continue
        if path.suffix not in (".json", ".csv", ".parquet"):
            raise ValueError(f"Unexpected input {path}")
        with path.open("rb") as infile:
            digest = hashlib.file_digest(infile, "sha256").hexdigest()
        lines.append(f"{digest}  {path.relative_to(DATA.parent).as_posix()}")
    return "\n".join(lines) + "\n"


def survival(s, method, vocab):
    # Start an independent call at every array cell. Moving left through a
    # path, the marginal value of reaching slot k is F(t+k+1)-F(t+k).
    ratio = s["ratio"]
    if method in (FULL, SPARSE):
        if method == SPARSE:
            ratio = s["rk128_11_100"]
        products = [np.ones_like(ratio)]
        for j in range(4):
            products.append(products[-1] * np.roll(ratio, -j, axis=1))
        return np.minimum.accumulate(products, axis=0)[1:]
    if method in (SHARED, "full"):
        return np.cumprod([np.roll(s[method], -j, axis=1) for j in range(4)], axis=0)
    if method != JOINT:
        raise KeyError(method)

    # Reconstruct each history from its bit string, with a separate tree
    # expansion from each depth. Only the head choice and count law are shared.
    def move(a, k):
        return np.roll(a, -k, axis=1)

    failures = {}
    for w in (2, 3):
        selected = histogram.heads(
            [np.ones_like(ratio), s["tail1"], s["tail2"]], (w,), vocab
        )[0]
        for mask in range(8):
            if w == 3 and mask >= 4:
                continue
            fail = np.zeros_like(ratio)
            for h in range(w):
                active = selected == h
                if h:
                    active &= s[f"tail{h}"] > 0
                a = (
                    s[f"rho{mask}_{h}"]
                    if mask
                    else (s[f"miss{h}"] if h else 1 - s["tv"])
                )
                prob = histogram.retained(histogram.capacity(vocab, 7 * (w - h) - 1))
                v = 0
                for coeff in reversed(prob):
                    v = coeff + v * a[active]
                fail[active] = v
            failures[w, mask] = fail
    levels = []
    for length in range(1, 5):
        total = np.zeros_like(ratio)
        for m in range(2**length):
            state = np.ones_like(ratio)
            mass = np.ones_like(ratio)
            visited = 0
            for j in range(length):
                w = (3, 3, 3, 2)[j]
                f = move(failures[w, visited], j)
                hit = (m >> j) & 1
                visited = 2 * visited + hit
                if hit:
                    r = move(ratio, j)
                    next_state = np.divide(
                        state, r, out=np.ones_like(r), where=r > 0
                    ).clip(max=1.0)
                    mass *= (1 - f) * np.divide(
                        r, state, out=np.zeros_like(r), where=state > 0
                    ).clip(max=1.0)
                    state = next_state
                else:
                    mass *= f * move(s["gumbel"], j)
            total += mass
        levels.append(total)
    return np.asarray(levels)


def backward(s, method, n, vocab):
    values = survival(s, method, vocab)
    b, h = s["p"].shape
    f = np.zeros((b, h + 5))
    for t in range(h - 1, -1, -1):
        saved = np.sum(
            values[:, :, t].T * (f[:, t + 1 : t + 5] - f[:, t + 2 : t + 6]), axis=1
        )
        f[:, t] = np.where(t < n, 1 + f[:, t + 1] - saved, 0)
    return f[:, 0]


def check_panel(d, p, label="main"):
    rows, n, s, v = load(p, label, strict=True)
    paths = d.prompts(p, label)
    if not paths.index.equals(pd.Index(rows.key)) or not np.array_equal(paths.n, n):
        raise ValueError("Corrupt key alignment")
    for tag in (SHARED, "full", FULL, SPARSE, JOINT):
        alt = backward(s, tag, n, v)
        np.testing.assert_allclose(alt, paths[tag], rtol=1e-11, atol=1e-10)
        if not math.isclose(
            100 * alt.sum() / n.sum(), d.rate(p, tag, label), abs_tol=2e-9
        ):
            raise ValueError("Incorrect estimand")
    if len(paths) != (512 if label == "main" else 192):
        raise ValueError("Wrong row count")
    if (n > 128).any() or (n < 1).any() or not ((n == 128) | rows.ended).all():
        raise ValueError("Wrong terminal rule")
    if not np.array_equal(
        s["ended"].sum(axis=1), rows.ended.to_numpy()
    ) or not np.array_equal(s["ended"][np.arange(len(n)), n - 1], rows.ended):
        raise ValueError("End marker before termination")
    if not (s["p"][np.arange(s["p"].shape[1])[None, :] < n[:, None]] > 0).all():
        raise ValueError("Impossible target path")
    # Select from the per-prompt costs again, independently of the bootstrap.
    if label == "main":
        task = paths.index.str.split("/").str[0]
        if sorted(pd.Series(task).value_counts()) != [128] * 4:
            raise ValueError("Wrong strata")
        folds = {
            name: (paths.loc[task != name], paths.loc[task == name])
            for name in sorted(set(task))
        }
    else:
        folds = {"instruct": (d.prompts(p), paths)}
    for family, columns in {
        TUNED: ("joint_wide_counts_",),
        GRID: ("joint_pub128_", "joint_more128_"),
        "tuned_narrow": ("joint_narrow_counts_",),
        "tuned_joint_all64": ("joint_pub64_", "joint_more64_"),
        "tuned_gumbel": ("gumbel",),
        "tuned_small": ("small",),
    }.items():
        held = 0
        for name, (train, test) in folds.items():
            cols = sorted(k for k in train if k.startswith(columns))
            if set(cols) - set(test):
                raise ValueError(f"Missing candidates for {label}/{family}")
            policy = d.tuning.at[(label, p, family, name), "choice"]
            losses = train[cols].sum()
            if losses[policy] - losses.min() > 1e-8:
                raise ValueError("Selected policy did not minimize training cost")
            held += test[policy].sum()
        np.testing.assert_allclose(
            100 * held / n.sum(), d.rate(p, family, label), atol=2e-9, rtol=0
        )
    print(
        f"Backward replay {label}/{p} across {len(rows)} paths and {sum(n):,} tokens",
        flush=True,
    )
    return rows.set_index("key").prompt_sha256


def inputs(d):
    ref = None
    for p in d.pairs:
        index = check_panel(d, p)
        if ref is None:
            ref = index
        if not index.equals(ref):
            raise ValueError("Unpaired prompt keys")
    stress = None
    for lab in d.stress:
        index = check_panel(d, "q3", lab)
        if stress is None:
            stress = index
        if not index.equals(stress):
            raise ValueError("Stress prompt mismatch")
    ns = {p: d.prompts(p).n.sum() for p in PRIMARY}
    if sum(ns.values()) != 241588:
        raise ValueError("Primary total changed")
    for k in (SHARED, JOINT, FULL, GRID, TUNED, "packet", "full", SPARSE):
        score = sum(d.rate(p, k) * ns[p] for p in PRIMARY) / sum(ns.values())
        np.testing.assert_allclose(score, d.rate("pool", k), rtol=0, atol=2e-9)
    anchors = {
        SHARED: 34.197298433,
        JOINT: 32.307336421,
        FULL: 32.281531683,
        TUNED: 31.637454470,
        GRID: 32.100864581,
    }
    for name, expected in anchors.items():
        np.testing.assert_allclose(d.rate("pool", name), expected, rtol=0, atol=5e-8)
    audit = json.loads((DATA / "audit/iterations.json").read_text())
    row = next(x for x in audit if x["d"] == "1/100")
    for key, field, want in [
        ("mean_tokens_after_two_calls", "full", "6.80765"),
        ("mean_tokens_after_two_calls", "short", "7.0106"),
        ("expected_calls", "full", "2.735"),
        ("expected_calls", "short", "2.98"),
    ]:
        section = row[key]["9"] if key == "expected_calls" else row[key]
        if Fraction(section[field]) != Fraction(want):
            raise ValueError("Exact check failed")
    summary = json.loads((d.path / "analysis.json").read_text())
    if (
        summary["replicates"] != 10000
        or not summary["require_all_columns"]
        or summary["seed"] != 3019317
        or set(summary["pooled"]) != set(PRIMARY)
    ):
        raise ValueError("Provisional data")
    return set(stress.index) if stress is not None else set()


def transport(d, keys):
    for panel in d.panels:
        metrics, tails, differences, unique = study(
            panel, DATA / "live" / panel, b=10000
        )
        if keys & unique:
            raise ValueError("Repeated live prompt")
        keys.update(unique)
        for records, target, dims in (
            (tails, d.tails, ["panel", "mode"]),
            (metrics, d.live, ["panel", "mode", "metric"]),
            (differences, d.live_contrasts, ["panel", "base", "alternative", "metric"]),
        ):
            frame = pd.DataFrame(records, columns=[*dims, *target.columns])
            pd.testing.assert_frame_equal(
                frame.set_index(dims).sort_index().loc[panel],
                target.loc[panel],
                check_dtype=False,
                atol=1e-8,
                rtol=1e-11,
            )
        print(f"Transport {panel} with {len(unique)} distinct prompts")
    if hasattr(d, "cache"):
        frame, unique = caches(DATA / "cache")
        if keys & unique:
            raise ValueError("Cache check prompt overlap")
        pd.testing.assert_frame_equal(
            frame.set_index(["pair", "aligned", "kind"]).sort_index(),
            d.cache,
            check_dtype=False,
            atol=1e-12,
            rtol=1e-9,
        )


def verify(d, partial=False, seal=False):
    if not partial and not seal and CHECKS.read_text() != fingerprint():
        raise ValueError(
            "Missing or changed input records. In a source checkout, run 'make records'."
        )
    seen = inputs(d)
    transport(d, seen)
    if not partial:
        if d.panels != LIVES or d.stress != STRESS:
            raise ValueError("Incomplete panels")
        with tempfile.TemporaryDirectory() as name:
            temp = Path(name)
            tables.main(d, temp)
            for file in temp.glob("*.tex"):
                if file.read_bytes() != (PAPER / "tables" / file.name).read_bytes():
                    raise ValueError(f"Stale manuscript table {file.name}")
        if seal:
            CHECKS.write_text(fingerprint())
    print("Checked estimands and artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Create the release input checksum manifest after validation",
    )
    parser.add_argument("--development", type=Path)
    args = parser.parse_args()
    if args.seal and args.development:
        parser.error("Cannot seal an incomplete run")
    verify(
        Data(args.development or SUMMARY, bool(args.development)),
        bool(args.development),
        args.seal,
    )
