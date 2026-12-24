# How Much Must a Speculative Verifier Send?

**Daoyu Dong** · University of Electronic Science and Technology of China

[Paper](artifacts/paper.pdf) · [Source](paper/paper.tex) · [Data and code](https://github.com/ddy314/packet-speculation/releases/download/v1/reproduction.tar.gz) · [Reproduction guide](docs/reproduction.md) · [中文](README.zh-CN.md)

A client runs a small language model. The server can check four proposed tokens in one pass, but it cannot run the client's model. If the two disagree, how can the client sample the right replacement without requesting a full probability vector?

![One request sends four token IDs and the previous choice. A reply carries candidate corrections and a bonus. With four fixed draft models, the count protocol takes 32.31 calls per 100 tokens.](docs/exchange.png)

The **count protocol** uploads 16 bytes and receives 112 bytes per block. Both endpoints generate random points from a shared seed. Counts tell the client which points fall under the target distribution. The client checks them against its draft. When no correction is available, it can revisit the entire decision, including one that seemed to accept a proposal. This preserves the target law for the supplied causal conditional probabilities.

## What the measurements show

- **Keep the draft fixed.** On four model pairs and 241,588 generated tokens, the protocol takes 32.31 expected verifier calls per 100 tokens. Shared sampling takes 34.20. A verifier that knows both distributions takes 32.28. Counts save 5.53% of shared sampling's calls and close 98.65% of the gap to full information. [Pooled estimates](results/tables/pooled.csv)
- **Allow the draft to change.** A sparse draft can win at default settings. When both methods select parameters on other tasks, Counts saves 1.44% of calls against a calibrated sparse upload at 128 bytes. On fresh IFEval prompts with Qwen3 1.7B, calibrated Sparse used slightly fewer calls in all four settings. Two of the four intervals included zero. At 64 bytes the calibrated token protocol does better than either block method. [Held-out choices](results/tables/tuning.csv)
- **Account for the link.** In a live Qwen3 0.6B to 1.7B run, Counts used 40.4% less server time per token than streaming. On the measured 233 ms link, the client received a complete answer in 8.16 s on average with Counts and 2.89 s with streaming. The sparse upload was also faster than Counts, at the cost of 124 upstream bytes per call instead of 16. [Timings](results/tables/live.csv) · [Message sizes](results/tables/tails.csv)

The communication cap includes both directions and the previous commitment. Prompt transmission, session setup and transport headers are separate. Exactness is a distributional guarantee. A fixed seed can give different text under different couplings. The [cache checks](results/tables/cache.csv) also measure when floating-point scoring depends on the grouping of tokens.

## Try a complete exchange

Use Python 3.12. The demo runs both endpoints with small prefix-dependent distributions. It prints message sizes, proposals and committed tokens.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make demo
```

Run `PYTHONPATH=. python scripts/demo.py --mode block_hist_small` for the 63-byte exchange. The [example](scripts/demo.py) uses the same [encoder and decoder](src/exchange.py) as the live tests. The [block recursion](src/joint.py) resolves the proposals locally using the [count codec](src/histogram.py).

## Check the paper

```sh
make test
make audit JOBS=4
make records
make verify
make reproduce
```

The tests and audits require a C++17 compiler. `make records` fetches the large per-position statistics in a Git checkout. The [full archive](https://github.com/ddy314/packet-speculation/releases/tag/v1) already includes them. No weights or GPU are needed to recompute the paper. The PDF build requires TeX Live, latexmk and Poppler. See the [reproduction guide](docs/reproduction.md) for the data layout, offline checks and optional inference recipes.

The paper distinguishes maximizing output after a fixed number of calls from minimizing calls to finish a request. A [rational enumeration](scripts/round_audit.py) checks the two-call example against [Sun et al., Algorithm 2](https://proceedings.iclr.cc/paper_files/paper/2025/file/3e710b42b1a9ed898f607ec0f4fcc971-Paper-Conference.pdf#page=4). The [completion theorem](paper/length.tex) gives the optimality statement for a fixed draft and an output-dependent stopping rule.
