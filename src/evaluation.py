"""From conditional sufficient statistics to expected calls on each prompt.

No tensor library or model is imported by the analysis. Models share prompt
IDs, while each model's actual path and stopping time are its own.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import blocks, histogram
from src.renewal import blind, choose_heads, packets, padded, renew, schedule
from src.value import decompose, recovery

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
PRIMARY = ("q25", "smol", "q3", "q8")
PAIRS = (*PRIMARY, "q14", "olmo", "q8bf")
STRESSES = ("stress-base", "stress-hot", "stress-top", "stress-seed")
TEMPS = (50, 70, 85, 100)


def load(pair, label="main", strict=True):
    path = DATA / "index" / label
    meta = json.loads((path / (pair + ".json")).read_text())
    index = pd.read_csv(path / (pair + ".csv"))
    primary = pd.read_parquet(DATA / label / (pair + ".parquet"))
    if primary[["key", "t"]].duplicated().any() or primary.isna().any().any():
        raise ValueError("Incomplete or duplicated path")
    key, n, s = padded(primary)
    if not np.array_equal(key, index["key"]) or not np.array_equal(n, index["n"]):
        raise ValueError(f"Mismatch between index and paths in {pair}")
    extras = (
        ["intervention", "controls", "credit"]
        if label == "main"
        else ["credit-" + label]
    )
    if label == "main" and (DATA / "coverage" / (pair + ".parquet")).exists():
        extras.append("coverage")
    for name in extras:
        file = DATA / name / (pair + ".parquet")
        if not file.exists():
            if strict and label == "main":
                raise FileNotFoundError(file)
            continue
        aux = pd.read_parquet(file)
        if not aux[["key", "t"]].equals(primary[["key", "t"]]):
            raise ValueError(f"Misaligned {file}")
        _, _, a = padded(aux)
        if name == "intervention":
            a = {"edit_" + k: x for k, x in a.items()}
            if not np.allclose(s["full"], a["edit_raw"], atol=1e-7):
                raise ValueError("Reference overlap mismatch")
        if name.startswith("credit"):
            if not np.array_equal(a["target_mass"], s["p"]):
                raise ValueError("Target path mismatch")
            raw = np.divide(s["q"], s["p"], out=np.zeros_like(s["p"]), where=s["p"] > 0)
            if not np.allclose(a["ratio"], raw, rtol=1e-6, atol=1e-8):
                raise ValueError("Draft path mismatch")
            for name in a:
                if not name.startswith("pub"):
                    continue
                comp = "s" + name[3:]
                paired = s.get(comp, a.get(comp))
                if paired is not None and not np.allclose(
                    paired, np.minimum(1.0, a[name]), rtol=1e-6, atol=1e-7
                ):
                    raise ValueError(f"Inconsistent {comp}")
            for k in ("packed64_6", "packed128_11"):
                if not np.allclose(
                    s[k],
                    np.minimum(1.0, a["rk" + k[6:] + "_100"]),
                    rtol=1e-6,
                    atol=1e-6,
                ):
                    raise ValueError(f"Inconsistent {k}")
        if s.keys() & a.keys() or any(not np.isfinite(x).all() for x in a.values()):
            raise ValueError(f"Invalid auxiliary columns in {file}")
        s.update(a)
    if strict and "more128_1_100" not in s:
        raise ValueError(f"Missing wide scan for {pair}/{label}")
    if not (
        np.all(s["time"] <= s["gumbel"] + 1e-7)
        and np.all(s["gumbel"] <= s["full"] + 1e-7)
    ):
        raise ValueError("Invalid one-step diagonal")
    return index, n, s, meta["vocab"]


def temperature(s, t):
    if t == 100:
        return s
    prefix = f"t{t}_"
    return {**s, **{k[len(prefix) :]: v for k, v in s.items() if k.startswith(prefix)}}


def basic(s, n, vocab, block=4):
    values = {}

    def score(d, keep=None):
        return renew(
            d, n, block, base=s["gumbel"], keep=s["time"] if keep is None else keep
        )[0]

    for k in (
        "independent",
        "gumbel",
        "full",
        "top1",
        "known1",
        "known3",
        "qsv64",
        "qsv128",
        "packed64_6",
        "packed128_11",
    ):
        values[k] = score(s[k])
    w = (8, 4)
    d = schedule(s, w)
    values["packet"] = score(d)
    values["small"] = score(schedule(s, (3,)))
    values["count"] = score(histogram.schedule(s, w, vocab))
    values["count_small"] = score(histogram.schedule(s, (3,), vocab))
    values["count_three"] = score(histogram.schedule(s, (6, 3, 2), vocab))
    values["no_head"] = score([packets(s, 0, k) for k in w])
    values["independent_coin"] = score(d, s["iid"])
    values["first_slots"] = score(d, np.zeros_like(s["time"]))
    h = choose_heads([np.ones_like(s["tv"]), s["tail1"], s["tail2"]], (3,))[0]
    values["balanced"] = score(np.choose(h, [blind(s, k, 3 - k) for k in range(3)]))
    values["block_full"] = blocks.count(blocks.optimal(blocks.uncapped(s), block), n)
    if not (
        np.all(values["packet"] + 1e-5 >= values["full"])
        and np.all(values["packet"] <= values["gumbel"] + 1e-5)
        and np.all(values["packet"] <= values["first_slots"] + 1e-5)
        and np.all(values["packet"] <= values["independent_coin"] + 1e-5)
    ):
        raise ValueError("Pathwise reserve inequality failed")
    return values


def measures(pair, label="main", strict=True):
    index, n, s, v = load(pair, label, strict)
    ctr = basic(s, n, v)
    for key, diagonal in s.items():
        if (
            key.startswith(("packed", "grid", "top", "s64_", "s128_"))
            and key not in ctr
        ):
            ctr[key] = renew(diagonal, n, 4)[0]
    for t in TEMPS:
        if t != 100 and f"t{t}_full" not in s:
            continue
        z = temperature(s, t)
        if t != 100:
            ctr[f"full_{t}"] = renew(z["full"], n, 4)[0]
            ctr[f"gumbel_{t}"] = renew(z["gumbel"], n, 4)[0]
            for name, w in [("packet", (8, 4)), ("small", (3,))]:
                ctr[f"{name}_{t}"] = renew(
                    schedule(z, w), n, 4, base=z["gumbel"], keep=z["time"]
                )[0]
        if "ratio" not in z or (t != 100 and f"t{t}_ratio" not in s):
            continue
        ctr[f"joint_full_{t}"] = blocks.count(blocks.optimal(z["ratio"]), n)
        for name, w in [("wide", blocks.WIDE), ("narrow", blocks.NARROW)]:
            for kind, compact in [("marks", False), ("counts", True)]:
                surv = blocks.bounded(z, w, v, compact)
                ctr[f"joint_{name}_{kind}_{t}"] = blocks.count(surv, n)
    for k, ratio in s.items():
        if k.startswith(("pub", "rk", "lattice", "more")):
            ctr["joint_" + k] = blocks.count(blocks.optimal(ratio), n)
        if k.startswith("more"):
            ctr[k] = renew(np.minimum(1.0, ratio), n, 4)[0]
    extra = {}
    for key in [
        "entropy",
        "tv",
        "head_mass",
        "range_p",
        "range_q",
        "full",
        "gumbel",
        "time",
        "iid",
    ]:
        extra[key] = s[key].sum(-1)
    if "edit_hard" in s:
        for k in [
            "hard",
            "partial25",
            "partial50",
            "partial75",
            "temp50",
            "temp70",
            "temp85",
            "temp115",
            "temp130",
            "mass",
            "shape",
        ]:
            ctr[k] = renew(s["edit_" + k], n, 4)[0]
        for k in ["hard", "temp70", "mass", "shape"]:
            effect = decompose(s["full"], s["edit_" + k], n, 4)
            extra[k + "_gain"] = effect.clip(min=0).sum(-1)
            extra[k + "_loss"] = (-effect).clip(min=0).sum(-1)
            extra[k + "_head"] = (effect * s["edit_head"]).sum(-1)
            extra[k + "_tail"] = (effect * (1.0 - s["edit_head"])).sum(-1)
        for k in ["ep", "eq", "gain", "loss", "slope", "qh", "ph", "sharph", "sharptv"]:
            extra[k] = s["edit_" + k].sum(-1)
        for m in [1, 3, 8, 12]:
            extra[f"bias{m}"] = (s["edit_null_bias"] * (1 - s["edit_tv"]) ** m).sum(-1)
    rec = recovery(s, n, 4, 12)
    extra.update(rec)
    pre_n = n.clip(max=32)
    prefix = {k: v[:, :32] for k, v in s.items()}
    short = basic(prefix, pre_n, v)
    short["denominator"] = pre_n
    if "edit_hard" in prefix:
        for k in ["hard", "temp70"]:
            short[k] = renew(prefix["edit_" + k], pre_n, 4)[0]
    for l in [1, 2, 3, 5, 6, 8, 12]:
        # Constant positional widths compare the scaling of the block mechanism.
        # The record cost changes with L and is reported separately.
        for k in ["gumbel", "full"]:
            ctr[f"depth{l}_{k}"] = renew(s[k], n, l)[0]
        ctr[f"depth{l}_packet"] = renew(
            schedule(s, (8, 4)[:l]), n, l, base=s["gumbel"], keep=s["time"]
        )[0]
        ctr[f"depth{l}_joint"] = blocks.count(blocks.optimal(blocks.uncapped(s), l), n)
    idx = pd.Index(index.key, name="key")
    return (
        index.set_index("key"),
        pd.DataFrame(ctr, index=idx),
        pd.DataFrame(extra, index=idx),
        pd.DataFrame(short, index=idx),
    )
