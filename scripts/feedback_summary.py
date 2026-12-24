"""Prompt streams are the sampling units. Policy seeds share paths and assignments."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze import SEED, B, ci
from src.evaluation import DATA, PRIMARY

MODES = ("centered", "sign", "reject", "output", "teacher", "fixed")
SEEDS = (3117, 10013, 74421)


def load(pair, seeds):
    parts = []
    reference = None
    idx = pd.read_csv(DATA / "index/main" / f"{pair}.csv").set_index("key")
    for seed in seeds:
        df = pd.read_csv(DATA / "adapt/main" / f"{pair}-primary-{seed}.csv")
        if (
            df.duplicated(["mode", "key"]).any()
            or len(df) != 512 * len(MODES)
            or set(df["mode"]) != set(MODES)
            or not (df.seed == seed).all()
            or df[["n", "adv", "calls", "ref", "visits", "tv_sum", "weight"]]
            .isna()
            .any()
            .any()
            or not np.array_equal(idx.loc[df.key].n, df.n)
        ):
            raise ValueError("Unpaired adaptive results")
        seq = df[df["mode"] == MODES[0]][["key", "lane", "n", "ref"]].reset_index(
            drop=True
        )
        if set(seq.key) != set(idx.index) or not np.array_equal(
            seq.groupby("lane").size(), np.full(32, 16)
        ):
            raise ValueError("Unexpected experimental unit")
        if reference is None:
            reference = seq
        for mode in MODES:
            np.testing.assert_array_equal(
                df[df["mode"] == mode][list(seq)].to_numpy(), reference.to_numpy()
            )
        df["step"] = df.groupby(["lane", "mode"]).cumcount() + 1
        df["weighted"] = df.weight * df.visits
        df["raw_saved"] = df.ref - df.calls
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def study(pair, df, b):
    fields = ["adv", "raw_saved", "weighted", "visits", "tv_sum", "n", "ref", "calls"]
    units = df.groupby(["lane", "mode"])[fields].sum().unstack("mode")
    rng = np.random.default_rng(SEED + 31)
    w = np.vstack(
        (np.ones((1, len(units))), rng.multinomial(32, np.full(32, 1 / 32), size=b))
    )

    def bootstrap(name):
        return w @ units[name][list(MODES)].to_numpy()

    n, visits = bootstrap("n"), bootstrap("visits")
    adv, raw = bootstrap("adv") * 100 / n, bootstrap("raw_saved") * 100 / n
    metrics = {
        "calls_saved": adv,
        "direct_saved": raw,
        "raw_calls": 100 * bootstrap("calls") / n,
        "adjusted_calls": 100 * bootstrap("ref") / n - adv,
        "mean_weight": bootstrap("weighted") / visits,
        "mean_tv_on_visits": bootstrap("tv_sum") / visits,
        "simulation_residual": raw - adv,
    }
    for j, label in enumerate(MODES):
        metrics[f"adv_vs_{label}"] = adv - adv[:, j, None]
    summary = [
        [pair, mode, k, *ci(y[:, j])]
        for k, y in metrics.items()
        for j, mode in enumerate(MODES)
    ]
    trials = []
    for (s, mode), part in df.groupby(["seed", "mode"]):
        trials.append(
            [
                pair,
                s,
                mode,
                100 * part.adv.sum() / part.n.sum(),
                100 * part.raw_saved.sum() / part.n.sum(),
                part.weighted.sum() / part.visits.sum(),
            ]
        )
    series = []
    for (step, mode), part in df.groupby(["step", "mode"]):
        a = part.groupby("lane")[fields].sum()
        series.append(
            [
                pair,
                step,
                mode,
                *ci((w @ a.weighted) / (w @ a.visits)),
                *ci(100 * (w @ a.adv) / (w @ a.n)),
            ]
        )
    return summary, trials, series


def main(out, b, seeds):
    out.mkdir(exist_ok=True, parents=True)
    pooled = [[], [], []]
    for p in PRIMARY:
        data = load(p, seeds)
        for table, rows in zip(pooled, study(p, data, b), strict=True):
            table.extend(rows)
    for name, fields, data in zip(
        ["feedback", "feedback_seeds", "feedback_steps"],
        [
            ["pair", "mode", "metric", "estimate", "lo", "hi"],
            ["pair", "seed", "mode", "calls_saved", "direct_saved", "mean_weight"],
            [
                "pair",
                "step",
                "mode",
                "weight",
                "weight_lo",
                "weight_hi",
                "gain",
                "gain_lo",
                "gain_hi",
            ],
        ],
        pooled,
        strict=True,
    ):
        df = pd.DataFrame(data, columns=fields)
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.9f")
        if name == "feedback":
            print(
                df[df.metric == "calls_saved"]
                .pivot(index="pair", columns="mode", values="estimate")
                .round(4)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DATA / "tables")
    p.add_argument("--replicates", type=int, default=B)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    if a.out == DATA / "tables" and (tuple(a.seeds) != SEEDS or a.replicates != B):
        p.error("Use a different folder for nonstandard runs")
    main(a.out, a.replicates, a.seeds)
