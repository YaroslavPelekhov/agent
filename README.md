# Decision-Impact Retrieval under Semantic–Utility Mismatch

This repository is a controlled, reproducible study of a simple question: under a fixed memory budget, should a transformer agent retrieve experiences because they *describe* something similar, or because they are predicted to change the current *decision* usefully?

The textual environment independently controls surface topic and a project convention that determines which of four tools is correct. In the aligned regime, topic similarity predicts the useful memory. In the mismatched regime, similar topics may require different tools and dissimilar topics may share a convention.

The proposed **Decision-Impact Retrieval (DIR)** is a 4.4M-parameter BERT cross-encoder trained on disjoint synthetic interaction logs. A pair is labeled useful only when applying the stored feedback action to the paired query would be correct. At evaluation, the model and its decay hyperparameter are frozen. All methods receive the same FIFO persistent bank of `B` experiences and place exactly `k` retrieved experiences in the transformer's runtime context.

Compared methods:

- `semantic`: cosine retrieval with the same frozen pretrained transformer backbone;
- `recency`: the `k` newest experiences;
- `random`: random experiences from the same bank;
- `decision`: DIR, the proposed decision-utility cross-encoder;
- `temporal_decision`: DIR with development-selected time decay;
- `oracle` and `no_memory`: upper and lower diagnostic controls.

## Reproduce

Python 3.11 and a CUDA GPU are recommended. The specified base model is downloaded from Hugging Face on first use.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m pytest
python -m decision_memory.experiment --config configs/main.json --output artifacts/main
```

The run writes per-decision rows, seed-level summaries, paired bootstrap tests, figures, the model-development audit, and an environment manifest under `artifacts/main/`. Test seeds are disjoint from transformer training (`1701/2701`) and time-decay development seeds (`9001+`).

## Protocol boundaries

- The latent rule and true action are used only by the environment/evaluator and to create development labels. They are unavailable to all non-oracle methods at test time.
- Every retrieved memory index is earlier than the query and at most `B` steps old.
- Training, decay selection, and reported test seeds are disjoint.
- The main claim is a paired interaction: `DIR - semantic` should be near zero when aligned and positive when mismatch is high.
- The independent boundary hypothesis is that unqualified decision equivalence becomes stale under rule drift; time-aware DIR should improve the first `B` post-drift decisions.

See [REPORT.md](REPORT.md) for the research report after reproducing the retained run.
