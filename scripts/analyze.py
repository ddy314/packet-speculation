"""Rebuild all numerical contrasts from compact conditional records.

Bootstrap columns share the exact same prompt resampling within a pair and,
when keys match, across pairs. Leading replicate zero is the point estimate.
"""

from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import DATA, PAIRS, PRIMARY, STRESSES, TEMPS, measures

SEED = 3019317
B = 10000


@cache
def design(keys, b):
    labels = np.array([k.split("/")[0] for k in keys])
    weights = np.ones((b + 1, len(keys)), dtype=np.float64)
    rng = np.random.default_rng(SEED)
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        weights[1:, idx] = rng.multinomial(
            len(idx), np.full(len(idx), 1.0 / len(idx)), size=b
        )
    return labels, weights


def ci(x):
    q = np.quantile(x[1:], [0.025, 0.975])
    return [float(x[0]), float(q[0]), float(q[1])]


def contrast(rates, baseline, edit):
    return ci(rates[edit] - rates[baseline])


def choices(calls):
    candidates = {
        "tuned_gumbel": [f"gumbel_{t}" if t != 100 else "gumbel" for t in TEMPS],
        "tuned_full": [f"full_{t}" if t != 100 else "full" for t in TEMPS],
        "tuned_small": [f"small_{t}" if t != 100 else "small" for t in TEMPS],
        "tuned_narrow": [f"joint_narrow_counts_{t}" for t in TEMPS],
        "tuned_token": [f"packet_{t}" if t != 100 else "packet" for t in TEMPS],
        "tuned_s64": [k for k in calls if k.startswith("s64_")],
        "tuned_s128": [k for k in calls if k.startswith("s128_")],
        "tuned_joint": [f"joint_wide_counts_{t}" for t in TEMPS],
        "tuned_joint_s64": [k for k in calls if k.startswith("joint_pub64_")],
        "tuned_joint_s128": [k for k in calls if k.startswith("joint_pub128_")],
        "tuned_joint_raw_s128": [
            k for k in calls if k.startswith("joint_pub128_") and k.endswith("_100")
        ],
        "tuned_joint_full": [f"joint_full_{t}" for t in TEMPS],
        "tuned_joint_all128": [
            k for k in calls if k.startswith(("joint_pub128_", "joint_more128_"))
        ],
        "tuned_joint_all64": [
            k for k in calls if k.startswith(("joint_pub64_", "joint_more64_"))
        ],
        "tuned_all128": [k for k in calls if k.startswith(("s128_", "more128_"))],
        "tuned_all64": [k for k in calls if k.startswith(("s64_", "more64_"))],
    }
    return {
        k: sorted(v)
        for k, v in candidates.items()
        if v and set(v) <= set(calls.columns)
    }


def fit_taskwise(idx, calls, weights, labels):
    """Select a temperature or sparse encoding on other tasks, including in each resample."""
    rates = {}
    selected = []
    sizes = weights @ idx.n.to_numpy()
    for name, cols in choices(calls).items():
        x = calls[cols].to_numpy()
        total = weights @ x
        aggregate = np.zeros(len(weights))
        for label in sorted(set(labels)):
            keep = labels == label
            test = np.ascontiguousarray(weights[:, keep]) @ x[keep]
            train = total - test
            winners = np.argmin(train, axis=1)
            chosen = test[np.arange(len(winners)), winners]
            aggregate += chosen
            selected.append(
                [
                    name,
                    label,
                    cols[winners[0]],
                    100 * chosen[0] / idx.n[keep].sum(),
                    (winners[1:] == winners[0]).mean(),
                ]
            )
        rates[name] = 100 * aggregate / sizes
    return rates, selected


def process(pair, label, out, b, strict, train=None):
    idx, c, x, short = measures(pair, label, strict)
    labels, w = design(tuple(idx.index), b)
    n = idx.n.to_numpy()
    denom = w @ n
    if not np.isfinite(c.to_numpy()).all():
        raise ValueError("Invalid outcome")
    rates = pd.DataFrame((w @ c.to_numpy()) * (100 / denom[:, None]), columns=c.columns)
    tuning = []
    if label == "main":
        more, tuning = fit_taskwise(idx, c, w, labels)
        rates = pd.concat([rates, pd.DataFrame(more)], axis=1)
    elif train is not None:
        for name, cols in choices(train).items():
            if not set(cols) <= set(c.columns):
                if strict:
                    raise ValueError(f"Missing transfer controls for {label}/{name}")
                continue
            win = train[cols].sum().idxmin()
            rates[name] = rates[win]
            tuning.append([name, "instruct", win, rates[name].iloc[0], np.nan])
    metrics = pd.DataFrame(
        (w @ x.to_numpy()) * (100 / denom[:, None]), columns=x.columns
    )
    metrics["refill_percent_rejections"] = 100 * metrics.refills / metrics.rejections
    for col in ["entropy", "tv", "ep", "eq", "qh", "ph", "range_p", "range_q"]:
        if col in metrics:
            metrics[col] = metrics[col] / 100
    # Exact unconditional entropy stored at each prefix. Token averages include
    # the last slot, whether the word was an end marker or the horizon.
    ratios = {}
    for name, ref in [
        ("packet", "full"),
        ("small", "full"),
        ("count", "full"),
        ("count_small", "full"),
        ("no_head", "full"),
        ("independent_coin", "full"),
        ("first_slots", "full"),
        ("joint_wide_marks_100", "block_full"),
        ("joint_wide_counts_100", "block_full"),
        ("joint_narrow_counts_100", "block_full"),
    ]:
        if name in rates:
            ratios["removed_" + name] = (
                100 * (rates.gumbel - rates[name]) / (rates.gumbel - rates[ref])
            )
            ratios["saving_" + name] = 100 * (rates.gumbel - rates[name]) / rates.gumbel
    extra = pd.concat([metrics, pd.DataFrame(ratios)], axis=1)
    quality = [[name, *ci(col.to_numpy())] for name, col in extra.items()]
    results = [[name, *ci(col.to_numpy())] for name, col in rates.items()]
    diffs = []
    for base, edits in [
        (
            "full",
            [
                "gumbel",
                "packet",
                "small",
                "packed64_6",
                "packed128_11",
                "count",
                "balanced",
                "block_full",
                "hard",
                "mass",
                "shape",
                "temp70",
                "temp50",
                "temp130",
                "joint_wide_marks_100",
                "joint_wide_counts_100",
            ],
        ),
        (
            "packet",
            [
                "gumbel",
                "small",
                "packed128_11",
                "known3",
                "no_head",
                "independent_coin",
                "first_slots",
                "count",
                "count_three",
                "packet_50",
                "packet_70",
                "packet_85",
                "tuned_token",
                "tuned_s128",
                "joint_wide_counts_100",
            ],
        ),
        (
            "small",
            ["count_small", "packed64_6", "tuned_s64", "joint_narrow_counts_100"],
        ),
        (
            "block_full",
            [
                "joint_wide_marks_100",
                "joint_wide_counts_100",
                "joint_narrow_counts_100",
                "joint_rk128_11_100",
                "joint_rk64_6_100",
                "joint_full_70",
                "joint_full_50",
                "joint_full_85",
                "gumbel",
            ],
        ),
        (
            "joint_wide_counts_100",
            [
                "gumbel",
                "joint_wide_marks_100",
                "joint_rk128_11_100",
                "joint_rk64_6_100",
                "joint_wide_counts_70",
                "joint_wide_counts_50",
                "joint_wide_counts_85",
                "tuned_joint_raw_s128",
                "tuned_joint",
                "tuned_joint_s128",
            ],
        ),
        (
            "tuned_joint",
            [
                "tuned_joint_s128",
                "tuned_joint_s64",
                "tuned_joint_all128",
                "tuned_joint_all64",
                "tuned_joint_full",
                "tuned_gumbel",
                "tuned_full",
                "tuned_token",
                "tuned_s128",
            ],
        ),
        ("tuned_token", ["tuned_s128", "tuned_s64", "tuned_full", "tuned_gumbel"]),
        ("tuned_narrow", ["tuned_small", "tuned_joint_s64"]),
    ]:
        if base in rates:
            for edit in edits:
                if edit in rates:
                    diffs.append([base, edit, *contrast(rates, base, edit)])
    slices = []
    conditions = {key: labels == key for key in sorted(set(labels))}
    conditions.update(
        {
            "untrimmed": ~idx.trimmed.to_numpy(),
            "low_repetition": idx.repeated4.to_numpy() <= 0.2,
            "ended": idx.ended.to_numpy(),
            "not_ended": ~idx.ended.to_numpy(),
        }
    )
    H = x.entropy.to_numpy() / n
    lo, hi = np.quantile(H, [0.25, 0.75])
    conditions.update(
        {"bottom_entropy_quartile": H <= lo, "top_entropy_quartile": H >= hi}
    )
    for kind, sel in conditions.items():
        if not sel.any():
            continue
        vals = c[sel].sum(axis=0) * 100 / n[sel].sum()
        slices.extend(
            [[kind, int(sel.sum()), int(n[sel].sum()), k, x] for k, x in vals.items()]
        )
    for k, value in short.drop(columns="denominator").sum().items():
        slices.append(
            [
                "first32",
                len(short),
                int(short.denominator.sum()),
                k,
                100 * value / short.denominator.sum(),
            ]
        )
    main = ["label", "pair"]
    interval = ["estimate", "lo", "hi"]

    def frame(rows, fields):
        return pd.DataFrame(
            [[label, pair, *row] for row in rows], columns=main + fields
        )

    print(
        label,
        pair,
        len(c),
        sum(n),
        "calls/100",
        {
            k: round(float(rates[k].iloc[0]), 4)
            for k in [
                "gumbel",
                "full",
                "packet",
                "block_full",
                "joint_wide_counts_100",
                "tuned_joint",
                "tuned_joint_s128",
            ]
            if k in rates
        },
        flush=True,
    )
    pp = out / "prompts"
    pp.mkdir(parents=True, exist_ok=True)
    table = c.join(x.add_prefix("aux_")).join(
        idx[["n", "ended", "trimmed", "repeated4"]]
    )
    table.to_parquet(
        pp / f"{label}-{pair}.parquet", compression="zstd", compression_level=8
    )
    return (
        {
            "calls": frame(results, ["method", *interval]),
            "contrasts": frame(diffs, ["base", "alternative", *interval]),
            "diagnostics": frame(quality, ["metric", *interval]),
            "slices": frame(
                slices, ["group", "prompts", "tokens", "method", "estimate"]
            ),
            "tuning": frame(
                tuning,
                ["class", "held_out", "choice", "estimate", "bootstrap_frequency"],
            ),
        },
        c,
        n,
        rates.filter(regex="^tuned_").copy(),
    )


def aggregate(raw, b):
    """Pooled ratio over the four originally selected pairs. Same prompt weights."""
    if not set(PRIMARY) <= raw.keys():
        return pd.DataFrame()
    base = raw[PRIMARY[0]][0]
    n = np.zeros(len(base))
    cols = sorted(set.intersection(*(set(raw[pair][0].columns) for pair in PRIMARY)))
    x = np.zeros((len(base), len(cols)))
    for pair in PRIMARY:
        c, sizes, _ = raw[pair]
        if not c.index.equals(base.index):
            raise ValueError("Pairing key drift")
        x += c[cols].to_numpy()
        n += sizes
    _, w = design(tuple(base.index), b)
    rates = pd.DataFrame(100 * (w @ x) / (w @ n)[:, None], columns=cols)
    tuned = sorted(set.intersection(*(set(raw[p][2].columns) for p in PRIMARY)))
    for key in tuned:
        rates[key] = sum(
            raw[p][2][key].to_numpy() * (w @ raw[p][1]) for p in PRIMARY
        ) / (w @ n)
    lines = [[k, *ci(r)] for k, r in rates.items()]
    comparisons = {
        "joint_wide_counts_100": [
            "joint_wide_marks_100",
            "joint_narrow_counts_100",
            "joint_rk128_11_100",
            "full",
            "packet",
            "tuned_joint_raw_s128",
            "gumbel",
        ],
        "packet": [
            "no_head",
            "small",
            "first_slots",
            "independent_coin",
            "count",
            "count_three",
            "balanced",
            "gumbel",
            "packed128_11",
            "known3",
        ],
        "tuned_joint": [
            "tuned_gumbel",
            "tuned_token",
            "tuned_joint_s64",
            "tuned_joint_s128",
            "tuned_joint_all128",
            "tuned_joint_all64",
            "tuned_joint_full",
            "tuned_full",
        ],
        "tuned_token": ["tuned_s128", "tuned_s64", "tuned_full", "tuned_gumbel"],
    }
    for base, edits in comparisons.items():
        for alt in edits:
            if base in rates and alt in rates:
                lines.append([f"{alt}_minus_{base}", *ci(rates[alt] - rates[base])])
    if "tuned_joint" in rates:
        for alt in ["tuned_joint_s128", "tuned_joint_all128", "tuned_gumbel"]:
            if alt not in rates:
                continue
            lines.append(
                [f"saving_vs_{alt}", *ci(100 * (1 - rates["tuned_joint"] / rates[alt]))]
            )
    for ref, test in [("full", "packet"), ("block_full", "joint_wide_counts_100")]:
        if test not in rates:
            continue
        for name, val in [
            ("excess_", rates[test] - rates[ref]),
            (
                "removed_",
                100 * (rates.gumbel - rates[test]) / (rates.gumbel - rates[ref]),
            ),
            ("saving_", 100 * (rates.gumbel - rates[test]) / rates.gumbel),
        ]:
            lines.append([name + test, *ci(val)])
    return pd.DataFrame(lines, columns=["method", "estimate", "lo", "hi"])


def main(pairs, out, b, strict, stress=True):
    out.mkdir(exist_ok=True, parents=True)
    data = []
    raw = {}
    for pair in pairs:
        doc, c, n, fitted = process(pair, "main", out, b, strict)
        raw[pair] = (c, n, fitted)
        data.append(doc)
    if stress:
        for label in STRESSES:
            doc, _, _, _ = process(
                "q3", label, out, b, strict, raw["q3"][0] if "q3" in raw else None
            )
            data.append(doc)
    for name in data[0]:
        frames = [d[name] for d in data if len(d[name])]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(
                out / (name + ".csv"), index=False, float_format="%.9f"
            )
    agg = aggregate(raw, b)
    if len(agg):
        agg.to_csv(out / "pooled.csv", index=False, float_format="%.9f")
    (out / "analysis.json").write_text(
        json.dumps(
            {
                "pairs": pairs,
                "replicates": b,
                "seed": SEED,
                "pooled": PRIMARY,
                "stress": stress,
                "require_all_columns": strict,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "pairs",
        nargs="*",
        default=[v for v in PAIRS if (DATA / "index/main" / (v + ".json")).exists()],
    )
    p.add_argument("--out", default=DATA / "tables", type=Path)
    p.add_argument("--replicates", type=int, default=B)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--skip-stress", action="store_true")
    a = p.parse_args()
    if a.partial and a.out == DATA / "tables":
        raise ValueError("Specify a development output folder with --out")
    main(a.pairs, a.out, a.replicates, not a.partial, not a.skip_stress)
