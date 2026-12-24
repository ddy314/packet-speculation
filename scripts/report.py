"""The same named estimands drive every table and plot in the paper."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluation import DATA, PRIMARY

ROOT = DATA.parent
PAPER = ROOT / "paper"
SUMMARY = DATA / "tables"
PAIRS = (*PRIMARY, "q14", "olmo")
CODES = {
    "q25": "Q2.5",
    "smol": "Smol",
    "q3": "Q3",
    "q8": "Q8",
    "q14": "Q14",
    "olmo": "OLMo",
}
NAMES = {
    "q25": "Qwen2.5",
    "smol": "SmolLM2",
    "q3": "Qwen3 1.7B",
    "q8": "Qwen3 8B",
    "q14": "Qwen3 14B",
    "olmo": "OLMo 2",
}
BRIEF = {
    "q25": "Qwen2.5",
    "smol": "SmolLM2",
    "q3": "Q3–1.7B",
    "q8": "Q3–8B",
    "q14": "Q3–14B",
    "olmo": "OLMo 2",
}
SHARED = "gumbel"
TOKEN = "packet"
JOINT = "joint_wide_counts_100"
MARKS = "joint_wide_marks_100"
FULL = "block_full"
SPARSE = "joint_rk128_11_100"
NARROW = "joint_narrow_counts_100"
TUNED = "tuned_joint"
GRID = "tuned_joint_all128"
STRESS = ("stress-base", "stress-seed", "stress-hot", "stress-top")
LIVES = ("wan", "joint", "sharp", "aligned")
LIVE_NAMES = {"wan": "Q3", "joint": "Q14", "sharp": "Q14 cold", "aligned": "Q14 fixed"}
LIVE_METHODS = {
    "server": "Stream",
    "shared": "Shared",
    "packet": "Token",
    "small": "Token 61",
    "adaptive": "Feedback",
    "sparse": "Sparse token",
    "interactive": "Retry",
    "head_retry": "Head + retry",
    "block_hist": "Counts",
    "block": "Marks",
    "block_hist_small": "Counts 63",
    "sparse_block": "Sparse",
    "sparse_block_small": "Sparse 64",
}
MEASURES = {
    "calls": ("label", "pair", "method"),
    "contrasts": ("label", "pair", "base", "alternative"),
    "diagnostics": ("label", "pair", "metric"),
    "pooled": ("method",),
    "slices": ("label", "pair", "group", "method"),
    "feedback": ("pair", "mode", "metric"),
    "live": ("panel", "mode", "metric"),
    "tails": ("panel", "mode"),
    "live_contrasts": ("panel", "base", "alternative", "metric"),
    "cache": ("pair", "aligned", "kind"),
    "tuning": ("label", "pair", "class", "held_out"),
}


class Data:
    def __init__(self, path=SUMMARY, partial=False):
        self.path = Path(path)
        for name, fields in MEASURES.items():
            p = self.path / (name + ".csv")
            if partial and not p.is_file():
                continue
            frame = pd.read_csv(p).set_index(list(fields)).sort_index()
            if frame.index.has_duplicates:
                raise ValueError(f"Duplicate {name} rows")
            setattr(self, name, frame)
        self.pairs = tuple(p for p in PAIRS if ("main", p, JOINT) in self.calls.index)
        self.stress = tuple(s for s in STRESS if (s, "q3", JOINT) in self.calls.index)
        self.panels = tuple(
            p
            for p in LIVES
            if hasattr(self, "live") and p in self.live.index.get_level_values("panel")
        )
        if not partial and (
            self.pairs != PAIRS or self.stress != STRESS or self.panels != LIVES
        ):
            raise ValueError("Incomplete release inputs")

    def rate(self, pair, method, label="main"):
        return float(
            self.pooled.at[method, "estimate"]
            if pair == "pool"
            else self.calls.at[(label, pair, method), "estimate"]
        )

    def diagnostic(self, pair, key, label="main"):
        return self.diagnostics.at[(label, pair, key), "estimate"]

    def delta(self, pair, ref, other, label="main"):
        if pair == "pool":
            return self.pooled.loc[other + "_minus_" + ref]
        return self.contrasts.loc[(label, pair, ref, other)]

    def field(self, panel, mode, key):
        return self.live.at[(panel, mode, key), "estimate"]

    def modes(self, panel):
        return [m for m in LIVE_METHODS if (panel, m) in self.tails.index]

    def prompts(self, pair, label="main"):
        return pd.read_parquet(self.path / "prompts" / f"{label}-{pair}.parquet")
