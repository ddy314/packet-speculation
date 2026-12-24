"""Generate independent target paths. Stream aligned BF16 logit pairs to a local cache."""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import zstandard as zstd
from transformers import AutoModelForCausalLM
from transformers import __version__ as transformers_version

from src.laws import law, quantile
from src.prompts import MODELS, PAIRS, ROOT, keyed_seed, prepare


class HostEmbedding(torch.nn.Module):
    """Store the read-only input table on the host. Only selected rows cross PCIe."""

    def __init__(self, embedding):
        super().__init__()
        self.weight = embedding.weight.detach().cpu()

    def forward(self, ids):
        return torch.nn.functional.embedding(ids.cpu(), self.weight).to(ids.device)


def model(name, nf4=None, dtype=torch.bfloat16, direct=False):
    if nf4 is None:
        nf4 = name == "Qwen3-8B"
    if nf4:
        from transformers import BitsAndBytesConfig

        cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        net = AutoModelForCausalLM.from_pretrained(
            MODELS / name,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
            quantization_config=cfg,
        ).eval()
        if (
            name == "Qwen3-8B"
            and torch.cuda.get_device_properties(0).total_memory < 10 * 2**30
        ):
            if net.config.tie_word_embeddings:
                raise ValueError("Host input table requires untied embeddings")
            net.set_input_embeddings(HostEmbedding(net.get_input_embeddings()))
            torch.cuda.empty_cache()
        return net
    if direct:
        return AutoModelForCausalLM.from_pretrained(
            MODELS / name,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
        ).eval()
    return (
        AutoModelForCausalLM.from_pretrained(
            MODELS / name,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )


def step(m, x, attention, cache, positions):
    out = m(
        input_ids=x,
        attention_mask=attention,
        position_ids=positions,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    return out.logits[:, -1].to(m.dtype), out.past_key_values


@torch.inference_mode()
def generate(target, draft, items, pad, horizon, opts, seed, stream):
    b = len(items)
    n = max(len(row["ids"]) for row in items)
    ids = torch.full((b, n), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    uniforms = []
    for i, row in enumerate(items):
        tokens = row["ids"]
        ids[i, -len(tokens) :] = torch.tensor(tokens)
        mask[i, -len(tokens) :] = 1
        uniforms.append(
            np.random.default_rng(keyed_seed(row["key"], seed)).random(horizon)
        )
        row.update(prompt_length=len(tokens), tokens=[])
    ids, mask = ids.cuda(), mask.cuda()
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    uniform = torch.from_numpy(np.array(uniforms).T.copy()).cuda()
    cache_t, cache_d = None, None
    end = target.generation_config.eos_token_id
    eos = set(end if isinstance(end, list) else [end])
    active = np.ones(b, dtype=bool)
    vocab = target.config.vocab_size
    assert draft.config.vocab_size == vocab
    for t in range(horizon):
        p_logits, cache_t = step(target, ids, mask, cache_t, positions)
        q_logits, cache_d = step(draft, ids, mask, cache_d, positions)
        p = law(p_logits, **opts)
        ids = quantile(p, uniform[t])[:, None]
        raw = torch.stack([p_logits, q_logits], dim=1).view(torch.int16).cpu().numpy()
        stream.write(raw[active].tobytes())
        for i, s in enumerate(ids.flatten().tolist()):
            if active[i]:
                items[i]["tokens"].append(s)
                if s in eos:
                    active[i] = False
        if not active.any():
            break
        positions = positions[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(ids)], -1)
    for row in items:
        row["ended"] = row["tokens"][-1] in eos
        row["n"] = len(row["tokens"])
        del row["ids"]
    return vocab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", choices=PAIRS)
    parser.add_argument("label")
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=71832)
    parser.add_argument("--max-prompt", type=int, default=512)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    root = ROOT / "tmp/paths" / args.label / args.pair
    root.mkdir(parents=True, exist_ok=True)
    options = {"temperature": args.temp, "top_p": args.top_p, "top_k": args.top_k}
    tok, records = prepare(args.pair, args.datasets, args.n, args.skip, args.max_prompt)
    print(
        f"Loaded {len(records)} prompts. Longest {len(records[-1]['ids'])}.", flush=True
    )
    start = time.monotonic()
    weights = None
    for chunk, ix in enumerate(range(0, len(records), args.batch)):
        part = root / f"batch-{chunk:04}"
        meta = part.with_suffix(".json")
        file = part.with_suffix(".zst")
        subset = records[ix : ix + args.batch]
        if meta.exists():
            old = json.loads(meta.read_text())
            if old["args"] != vars(args) or [r["key"] for r in subset] != [
                r["key"] for r in old["records"]
            ]:
                raise ValueError(f"{meta}: incompatible arguments")
            if file.exists() and old["bytes"] == file.stat().st_size:
                continue
        if weights is None:
            weights = tuple(
                model(name, nf4=(args.pair == "q8" and j == 0))
                for j, name in enumerate(PAIRS[args.pair])
            )
        before = time.monotonic()
        tmp = part.with_suffix(".partial")
        with (
            tmp.open("wb") as raw,
            zstd.ZstdCompressor(level=1, threads=2, write_checksum=True).stream_writer(
                raw
            ) as out,
        ):
            vocab = generate(
                *weights,
                subset,
                tok.pad_token_id,
                args.horizon,
                options,
                args.seed,
                out,
            )
        tmp.replace(file)
        info = {
            "args": vars(args),
            "law": options,
            "vocab": vocab,
            "records": subset,
            "bytes": file.stat().st_size,
            "torch": torch.__version__,
            "transformers": transformers_version,
            "device": torch.cuda.get_device_name(0),
        }
        tmp.write_text(json.dumps(info, sort_keys=True) + "\n")
        tmp.replace(meta)
        print(
            chunk + 1,
            ix + len(subset),
            sum(r["n"] for r in subset),
            f"{time.monotonic() - before:.1f}s",
            f"{file.stat().st_size / 1e6:.0f} MB",
            f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB",
            f"elapsed {time.monotonic() - start:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
