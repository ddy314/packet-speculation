"""Public prompt IDs and pinned pairs, with no use of reference continuations."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("PACKET_MODELS", ROOT / "tmp/models"))
DATA = ROOT / "tmp/datasets"
PAIRS = {
    "q25": ("Qwen2.5-1.5B-Instruct", "Qwen2.5-0.5B-Instruct"),
    "smol": ("SmolLM2-1.7B-Instruct", "SmolLM2-135M-Instruct"),
    "q3": ("Qwen3-1.7B", "Qwen3-0.6B"),
    "q8": ("Qwen3-8B", "Qwen3-0.6B"),
    "q8bf": ("Qwen3-8B", "Qwen3-0.6B"),
    "q14": ("Qwen3-14B", "Qwen3-0.6B"),
    "olmo": ("OLMo-2-1124-7B-Instruct", "OLMo-2-0425-1B-Instruct"),
}
NAMES = {
    "gsm": "GSM8K",
    "chat": "No Robots",
    "multi": "Aya",
    "code": "HumanEval",
    "pref": "UltraFeedback",
    "mbpp": "MBPP",
    "instruct": "IFEval",
}


def rows(dataset):
    """Read the minimal columns. Never import candidate completions as code."""
    if dataset == "instruct":
        prompts = [
            json.loads(x)["prompt"]
            for x in (DATA / "instruct.jsonl").read_text().splitlines()
        ]
    else:
        field = {"gsm": "question", "multi": "inputs", "mbpp": "text"}.get(
            dataset, "prompt"
        )
        prompts = pq.read_table(DATA / (dataset + ".parquet"), columns=[field])[
            field
        ].to_pylist()
    for ix, prompt in enumerate(prompts):
        if not prompt or not prompt.strip():
            continue
        if dataset == "code":
            prompt = "Complete the following Python function.\n\n" + prompt
        elif dataset == "mbpp":
            prompt = "Write a Python function for the following task.\n\n" + prompt
        yield ix, prompt


def keyed_seed(key, seed):
    return int.from_bytes(
        hashlib.sha256(f"{seed}|{key}".encode()).digest()[:8], "little"
    )


def choose(dataset, n, seed=20261224, skip=0):
    entries = sorted(rows(dataset), key=lambda r: keyed_seed(f"{dataset}/{r[0]}", seed))
    seen = set()
    selection = []
    for ix, prompt in entries:
        fingerprint = hashlib.sha256(prompt.strip().encode()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        selection.append(
            {"key": f"{dataset}/{ix}", "sha256": fingerprint, "prompt": prompt}
        )
    if len(selection) < skip + n:
        raise ValueError(f"{dataset} has only {len(selection)} unique prompts")
    return selection[skip : skip + n]


def tokenizer(pair):
    from transformers import AutoTokenizer

    target, draft = [
        AutoTokenizer.from_pretrained(MODELS / name, local_files_only=True)
        for name in PAIRS[pair]
    ]
    if target.get_vocab() != draft.get_vocab():
        raise ValueError(f"Tokenizer maps disagree in {pair}")
    return target


def render(tok, prompt, max_prompt=512):
    """Use the target's chat template, preserving both ends of long prompts."""

    def apply(text):
        return tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    ids = apply(prompt)
    if len(ids) > max_prompt:
        tail = max_prompt // 2
        ids = ids[: max_prompt - tail] + ids[-tail:]
        return ids, True
    return ids, False


def prepare(pair, datasets, n, skip=0, max_prompt=512):
    tok = tokenizer(pair)
    records = []
    for ds in datasets:
        for row in choose(ds, n, skip=skip):
            txt = row.pop("prompt")
            ids, trimmed = render(tok, txt, max_prompt)
            records.append({**row, "ids": ids, "trimmed": trimmed})
    records.sort(key=lambda r: (len(r["ids"]), r["key"]))
    return tok, records
