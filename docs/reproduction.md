# Reproducing the results

The paper uses three different kinds of evidence. The exact audits run on small finite laws. Conditional replay holds a sampled target continuation fixed and integrates the verification decisions. The live measurements run both models and time a byte stream. Each can be checked independently.

## Start with the recorded experiments

The [v1 archive](https://github.com/ddy314/packet-speculation/releases/download/v1/reproduction.tar.gz) includes the source, compact records, tables, figures and paper. Unpack it and work inside `packet-speculation/`. A Git checkout has the same code but omits the large per-position files. Use `make records` in a checkout, or `python scripts/records.py --archive /path/to/reproduction.tar.gz` for a local copy. The installer verifies the recorded hashes and leaves modified files untouched.

Use Python 3.12 on Linux. To run all the checks, install GNU Make, a C++17 compiler, TeX Live with pdfLaTeX, BibTeX, latexmk, Libertine and the standard science and extra LaTeX packages, plus Poppler's `pdfinfo` and `pdftotext`. The package list for CPU analysis is pinned in [requirements.txt](../requirements.txt).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make records
make verify
make reproduce
```

In the full archive, `make records` checks local inputs and makes no network request. After installing the Python packages and build tools, every step below works offline.

| Goal | Command | What is checked or built |
| --- | --- | --- |
| Inspect one request | `make demo` | Actual upload and download buffers, rollback and emitted IDs on a six-token vocabulary |
| Run unit tests | `make test` | CPU implementation, codecs, samplers, call accounting and data integrity |
| Re-run the exact and serialized checks | `make audit JOBS=4` | Rational enumerations, two-call example and 500,000 short serialized generations, compared with [saved outputs](../results/audit) |
| Check the recorded estimates | `make verify` | SHA-256 manifest, prompt pairing and stopping, independent backward calculation of calls, tuning, live records and manuscript tables |
| Refit all summaries | `make analysis` | Estimates, 10,000 prompt or stream bootstrap draws and tabular summaries in `results/tables/` |
| Redraw the figures and tables | `make figures` | TeX tables and vector PDFs in `paper/` |
| Typeset the paper | `make paper` | [Two-column PDF](../artifacts/paper.pdf) using the supplied figures and tables |
| Inspect the alternate layout | `make preview` | [ICLR format preview](../artifacts/iclr-preview.pdf) with an explicit draft header |
| Rebuild from recorded inputs | `make reproduce` | Analysis, figures, verification and two-column PDF, in that order |

The [manuscript archive](https://github.com/ddy314/packet-speculation/releases/download/v1/paper-source.tar.gz) is independent of the analysis. Extract it into an empty folder and run `pdflatex paper.tex` three times there to settle the references and PDF bookmarks. It contains a generated bibliography, all figures and all tables.

## Read a result

Use `results/tables/pooled.csv` for ratios over the four primary pairs. Each numerator is a sum of conditional expected calls. Each denominator is the total number of emitted tokens on the same paths. For the reported unit, multiply the ratio by 100. The following example reads the small summary directly.

```python
import pandas as pd

rates = pd.read_csv("results/tables/pooled.csv", index_col="method")
shared, counts, full = rates.loc[
    ["gumbel", "joint_wide_counts_100", "block_full"], "estimate"
]
print(f"{counts:.2f} calls per 100 tokens")
print(f"{100 * (shared - counts) / (shared - full):.2f}% of the gap closed")
print(f"{100 * (1 - counts / shared):.2f}% fewer calls than shared sampling")
```

The two percentages have different denominators. They measure verifier calls. For elapsed time use `live.csv` and `live_contrasts.csv`. Within a study, each contrast is the alternative minus the base. Time fields ending in `_ms` measure milliseconds per emitted token. The `_request` and `_call` suffixes identify other denominators. A positive `break_even_ms` is a modeled round-trip threshold with fixed measured endpoint work and zero serialization cost. It is not a measured latency at a second link speed.

| Paper name | Replay column | Live mode |
| --- | --- | --- |
| Shared | `gumbel` | `shared` |
| Token, at most 128 bytes | `packet` | `packet` |
| Maximal token test | `full` | `interactive` and `head_retry` recover this law with a possible second trip |
| Marks | `joint_wide_marks_100` | Evaluated by replay |
| Counts | `joint_wide_counts_100` | `block_hist` |
| Counts, 63 bytes | `joint_narrow_counts_100` | Evaluated by replay |
| Sparse, 11 labels | `joint_rk128_11_100` | `sparse_block` |
| Full block | `block_full` | Requires both distributions |
| Calibrated Counts | `tuned_joint` | Evaluated by replay |
| Calibrated Sparse | `tuned_joint_all128` | Evaluated by replay |

## Data map

- [Model pins](../config/models.json) and [dataset pins](../config/datasets.json) identify revisions and file checksums. [Prompt selection](../src/prompts.py) uses the original row index and a deterministic key. A key such as `gsm/42` means row 42 of the pinned split. Prompt and generated-token digests, lengths, end flags and environment versions are in `results/index/`.
- `results/main/` and `results/stress-*/` contain conditional statistics for each emitted position, keyed by `key,t`. In the stored data `p` and `q` are the target and draft masses of the emitted label. The fields `full`, `gumbel` and `time` are conditional probabilities of continuing, or of continuing for free in the last case.
- `results/credit*/` stores unclipped draft-to-target ratios and conditional packet miss factors for up to eight histories. `results/controls/`, `coverage/` and `intervention/` supply the temperature, sparse support and draft edit controls. Some panels store these columns together. [The reader](../src/evaluation.py) aligns keys and checks the probabilities before analysis.
- `results/pilot/` contains development decisions. `results/adapt/main/` stores the realized call counts, value adjustments and weights for the feedback experiment. Bootstrap units here are streams of 16 prompts, with three simulation seeds per stream.
- `results/tables/prompts/` contains one row per prompt and panel. `calls.csv`, `contrasts.csv` and `tuning.csv` report individual pairs and held-out choices. In `tuning.csv`, the transfer choices are fixed on the four main tasks, so their bootstrap selection frequency is blank.
- `results/live/` contains configurations, per-request timings and per-exchange records. `results/cache/` compares two suffixes and two scoring shapes at the same committed prefixes. `results/tables/tails.csv` reports observed maxima and timing quantiles. `results/checksums.sha256` covers the input records. Tables and plots are regenerated from them.

The public records omit prompt text, continuations, token ID sequences, model weights and dense logits. They suffice to recompute the stated conditional expectations and intervals. Evaluating a new coupling that needs other parts of the distributions may require model inference.

## Optional model runs

Use a fresh checkout for new inference. These commands write new measurements into `results/`. The release checksums and numerical anchors refer to the published run. Different arithmetic, kernels, weights or networks can change new measurements. Run `make analysis figures` on a fully regenerated set.

### Primary paths and feedback

For a CUDA setup, install the model dependencies in a separate environment with a compatible driver. `make test-models` includes tiny randomly initialized models and exercises both cache layouts. The reference run retained about 88 GiB of compressed logits and 28 GiB of local model files. Allow additional disk space for intermediate files. `PACKET_MODELS` overrides the default weight directory `tmp/models/`.

```sh
python -m pip install -r requirements-models.txt
make test-models
python scripts/fetch_data.py
python scripts/fetch_models.py Qwen2.5-1.5B-Instruct Qwen2.5-0.5B-Instruct \
    SmolLM2-1.7B-Instruct SmolLM2-135M-Instruct Qwen3-0.6B Qwen3-1.7B Qwen3-8B
bash scripts/generate_primary.sh
```

This recipe includes the two development pairs, four primary pairs, all draft controls and the feedback simulations. The downloaders use public, pinned files. Each model and dataset remains subject to its original terms. No reference answer is executed.

### OLMo 2, transfer, live link and rollback

[The two-endpoint runner](../cloud/experiments.sh) takes an existing GPU session name accepted by the Google Colab CLI. The client needs the Qwen3 0.6B model, IFEval, the native library and its own CUDA device. The server uses the installed PyTorch and CUDA runtime and adds the pinned interfaces under `.deps/`. The setup command uploads source and configurations only, then fetches public weights and data on the server. The recorded server was a T4. Use an otherwise idle connection for the live panel.

```sh
make native
bash cloud/experiments.sh "$SESSION" prepare
bash cloud/experiments.sh "$SESSION" paths
bash cloud/experiments.sh "$SESSION" live
bash cloud/experiments.sh "$SESSION" checks
```

The client verifies each streamed batch before saving it in `tmp/chunks/`. A second pass on a panel must match its saved IDs and probability records. A live trial is saved in `tmp/live/` after endpoint checks. Cache checks are saved per prompt in `tmp/cache/`. Repeating a phase resumes from its completed local records. After confirming that all phases have finished, release the session through the provider. The scripts neither allocate an instance nor close one owned by another user.
