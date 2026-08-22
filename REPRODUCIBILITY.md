# Reproducibility and artifact map

## Frozen protocol

The retained experiment uses three disjoint sources of randomness:

- utility cross-encoder training: seeds `1701` and `2701`;
- temporal-decay selection: development seeds `9001, 9007, 9011, 9013`;
- reported evaluation: the 12 seeds in `configs/main.json`.

No reported test outcome is used to train the transformer or select the decay constant. The selected value is `tau=4.0`; all candidate values and development scores are retained in `artifacts/main/decay_calibration.json`.

## Exact commands

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m pytest
python -m decision_memory.experiment \
  --config configs/main.json \
  --output artifacts/main \
  --force-train
python -m decision_memory.audit \
  --config configs/main.json \
  --artifacts artifacts/main
```

The retained Windows/CUDA run took about 22.5 minutes on an NVIDIA RTX 4070 Ti SUPER. CPU execution is supported but substantially slower. The Hugging Face model `google/bert_uncased_L-2_H-128_A-2` is downloaded on first use.

## Artifact map

| Question | Artifact |
|---|---|
| Exact configuration | `configs/main.json` |
| Transformer training curve | `artifacts/model/training_metrics.json` |
| Frozen transformer weights | `artifacts/model/utility_cross_encoder.pt` |
| Decay development audit | `artifacts/main/decay_calibration.json` |
| Every evaluated decision | `artifacts/main/episode_results.csv` |
| Seed-level independent units | `artifacts/main/seed_summary.csv` |
| Pre/early/late drift summaries | `artifacts/main/seed_phase_summary.csv` |
| Mechanism correlations | `artifacts/main/diagnostics.csv` |
| Preregistered paired contrasts | `artifacts/main/hypothesis_tests.json` |
| Runtime and software manifest | `artifacts/main/run_manifest.json` |
| Cardinality and SHA-256 audit | `artifacts/main/integrity_audit.json` |

## Integrity conditions

The audit requires exactly 204 seed-condition configurations, 7 methods, 196 evaluated decisions per method and configuration, and 279,888 unique decision rows. It checks method completeness, time bounds, binary outcomes, budget compliance and disjoint development/test seeds, then hashes the retained evidence files.

## Scope of reproducibility

The repository reproduces the controlled synthetic claim. It does not reproduce DeMem, conversational benchmarks, or the benchmark runs in the supplied anonymous review manuscript. Those works informed the research question and protocol discipline, not the retained numbers here.
