# Reproducibility and artifact map

## Frozen protocol

Three sources of randomness are disjoint:

- cross-encoder training: seeds `3101` (utility) and `3102` (descriptive);
- temporal-decay selection: development seeds `9001, 9007, 9011, 9013`;
- reported evaluation: the 12 seeds in `configs/main.json`.

No reported evaluation outcome trains either transformer or selects temporal decay. The development-selected value is `tau=8.0`; all candidates and seed-level development scores remain in `artifacts/main/decay_calibration.json`. Training and test use different natural-language renderings of the latent conventions.

## Exact commands

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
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
python scripts/build_release_artifacts.py
```

The publication PDF is generated independently from the retained evidence using the canonical LaTeX source:

```powershell
powershell -ExecutionPolicy Bypass -File paper/build.ps1
```

This runs `pdflatex`, BibTeX, and two final `pdflatex` passes, then writes `output/pdf/decision_impact_memory_report.pdf`.

The retained Windows/CUDA run took 1,082.9 seconds (18.0 minutes) on an NVIDIA RTX 4070 Ti SUPER with PyTorch 2.5.1+cu121. CPU execution is supported but slower. The specified Hugging Face checkpoint is downloaded on first use.

## Artifact map

| Question | Evidence |
|---|---|
| Exact experimental grid | `configs/main.json` |
| Frozen hypotheses and estimands | `PROTOCOL.md` |
| Utility model learning curve | `artifacts/model/training_metrics_utility.json` |
| Matched descriptive learning curve | `artifacts/model/training_metrics_descriptive.json` |
| Frozen transformer weights | `artifacts/model/*_cross_encoder.pt` |
| Decay selection audit | `artifacts/main/decay_calibration.json` |
| Every evaluated decision | `artifacts/main/episode_results.csv` |
| Independent seed-level units | `artifacts/main/seed_summary.csv` |
| Drift phase summaries | `artifacts/main/seed_phase_summary.csv` |
| Mechanism correlations | `artifacts/main/diagnostics.csv` |
| Primary paired contrasts | `artifacts/main/hypothesis_tests.json` |
| Publication tables | `artifacts/main/headline_results.csv`, `mechanism_results.csv`, `drift_results.csv` |
| Runtime and software environment | `artifacts/main/run_manifest.json` |
| Cardinality and SHA-256 audit | `artifacts/main/integrity_audit.json` |
| Canonical paper source | `paper/main.tex`, `paper/references.bib` |
| Deterministic PDF build entry point | `paper/build.ps1` |

## Integrity conditions

The release audit requires exactly 204 seed-condition configurations, 8 methods, 196 evaluated decisions per method and configuration, and 319,872 unique decision rows. It checks method completeness, time bounds, binary outcomes, bank-budget compliance, and disjoint development/evaluation seeds before hashing retained evidence and both model checkpoints.

## Statistical unit

The independent unit is a generated session seed. Accuracy is first aggregated within each seed-condition-method cell. Reported paired intervals resample the 12 seed-wise contrasts with 10,000 bootstrap draws. Timesteps are never treated as independent replicates.

## Scope of reproducibility

The repository reproduces the controlled synthetic claim only. It does not reproduce unrelated conversational benchmarks or external manuscript experiments. The supplied manuscript informed the research question and reporting discipline, not the retained numbers.
