# How Much Must a Speculative Verifier Send?

**Daoyu Dong** · University of Electronic Science and Technology of China

A client runs a small language model. The server can check four proposed tokens in one pass, but it cannot run the client's model. If the two disagree, how can the client sample the right replacement without requesting a full probability vector?

![One request sends four token IDs and the previous choice. A reply carries candidate corrections and a bonus. With four fixed draft models, the count protocol takes 32.31 calls per 100 tokens.](docs/exchange.png)

The **count protocol** sends 16 bytes and receives 112 bytes per block. It encodes candidate corrections with shared randomness. If the search misses, the client can revisit the whole decision, including one that appeared to accept a proposal. That step keeps the output distribution exact for the supplied conditional probabilities.

On four model pairs and 241,588 generated tokens, the protocol needs **32.31 expected verifier calls per 100 tokens**. Shared sampling takes 34.20 and a verifier with both distributions takes 32.28. These estimates keep the draft fixed. A sparse draft changes the comparison, and latency also depends on the link.

## Run a complete exchange

Use Python 3.12. The demo runs both endpoints with small, prefix-dependent distributions and displays the message sizes, proposals and committed tokens.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make demo
```

Run `PYTHONPATH=. python scripts/demo.py --mode block_hist_small` to use a 63-byte exchange. Both caps count application bytes in both directions, including the prior decision. Prompt setup and transport headers are separate.

## Check the implementation

```sh
make test
make audit JOBS=4
```

The tests use a C++17 compiler. The audits enumerate small distributions, compute exact rational probabilities on depth-four trees, and compare serialized trials with the saved [audit records](results/audit). No model weights are required.

- [Exchange](src/exchange.py) builds and reads each message.
- [Joint verification](src/joint.py) resolves a block using the [count codec](src/histogram.py).
- [Cost calculation](src/renewal.py) integrates verifier calls over a target path.
- [Two-call example](scripts/round_audit.py) checks why a fixed number of calls and a fixed output length can lead to different choices.

The manuscript and full replay data will be linked here after the end-to-end checks.
