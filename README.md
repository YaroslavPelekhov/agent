# When Similarity Misleads

## Decision-impact retrieval for budgeted lifelong agents

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Tests](https://github.com/YaroslavPelekhov/agent/actions/workflows/ci.yml/badge.svg)](https://github.com/YaroslavPelekhov/agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2E7D32.svg)](LICENSE)
[![Artifact audit](https://img.shields.io/badge/artifact%20audit-PASS-0B7A75.svg)](artifacts/main/integrity_audit.json)

What should a lifelong agent remember when the most similar past episode is not the one that helps its next decision?

This repository provides a controlled, fully auditable test of that question. It compares **Decision-Impact Retrieval (DIR)** with semantic retrieval in a sequential textual environment where descriptive similarity and action utility can be independently varied. Every method receives the same FIFO memory bank and the same `k=5` context slots.

> **Headline result.** Against a matched 4.39M-parameter descriptive cross-encoder, DIR is **6.5 percentage points worse** when description and utility are aligned, but **61.1 points better** under maximal mismatch. The paired difference-in-differences is **+67.7 points**, 95% bootstrap CI **[65.5, 69.7]**.

![Accuracy under controlled semantic-utility mismatch](artifacts/main/mismatch_accuracy.png)

### Why the comparison is hard to dismiss

| Design requirement | Implementation |
|---|---|
| Matched learnable control | Utility and descriptive retrievers use the same tiny BERT, 12,000 training pairs, 2,000 validation pairs, 3 epochs, and inference budget. |
| Lexical holdout | Training uses coded convention templates; all evaluated sessions use unseen uncoded wording. |
| Controlled identification | A single intervention parameter changes topic-rule coupling while holding action rules, model capacity, bank size, and context slots fixed. |
| Independent uncertainty | All intervals are paired over 12 held-out session seeds, not over correlated token-level or timestep rows. |
| Frozen selection | Temporal decay is selected only on four development seeds; model training, development, and evaluation seeds are disjoint. |
| Auditable evidence | 319,872 decision rows, seed summaries, tests, manifests, model weights, hashes, and figures are retained. |

### Core results

| Semantic-utility mismatch | Descriptive XE | Semantic cosine | DIR |
|---:|---:|---:|---:|
| 0.00 (aligned) | **98.9%** | 92.2% | 92.3% |
| 0.50 | 50.0% | 48.6% | **88.7%** |
| 1.00 (decoupled) | 26.1% | 25.7% | **87.2%** |

The mechanism moves with the outcome. At maximal mismatch, DIR retains a mean rule-score Spearman correlation of **0.489**, while the matched descriptive model collapses to **0.016**. Its retrieved rule precision is **0.630** versus **0.131** for the descriptive model.

### Study map

```text
past feedback bank (B)       current text query
          |                         |
          +-------- pair scorer ----+
                     |
        semantic / descriptive / decision-impact
                     |
              top-k memories (k=5)
                     |
          evidence-weighted action decision
                     |
            accuracy, regret, mechanism
```

### Reproduce

Python 3.10+ is supported; a CUDA GPU is recommended. The base model is downloaded from Hugging Face on first use.

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m pytest
python -m decision_memory.experiment --config configs/main.json --output artifacts/main --force-train
python -m decision_memory.audit --config configs/main.json --artifacts artifacts/main
python scripts/build_release_artifacts.py
```

Build the canonical paper from LaTeX (a TeX distribution with `pdflatex` and BibTeX is required):

```powershell
powershell -ExecutionPolicy Bypass -File paper/build.ps1
```

The retained CUDA run took 18.0 minutes on an NVIDIA RTX 4070 Ti SUPER. A lightweight test suite does not download or train a transformer.

### Research artifact

- [Canonical LaTeX report](paper/main.tex) - publication source for the main report; bibliography is in [`paper/references.bib`](paper/references.bib).
- [Research report](REPORT.md) - web-readable companion with the full argument, estimands, results, mechanism checks, and limitations.
- [Russian interview guide](INTERVIEW_GUIDE_RU.txt) - detailed technical explanation, implementation caveats, and prepared interview answers.
- [Simple Russian explanation](INTERVIEW_GUIDE_SIMPLE_RU.txt) - all methods, formulas, figures, results, and future work in plain language.
- [Russian chapter-by-chapter companion](ARTICLE_BY_CHAPTER_RU.txt) - follows the PDF structure section by section, including every formula, table, figure, and appendix.
- [Frozen protocol](PROTOCOL.md) - interventions, partitions, primary contrasts, and claim boundaries.
- [Reproducibility guide](REPRODUCIBILITY.md) - exact commands and evidence map.
- [Model and data cards](CARDS.md) - intended use, data generation, risks, and non-claims.
- [Camera-ready PDF](output/pdf/decision_impact_memory_report.pdf) - compiled from the canonical LaTeX source with figures, tables, equations, and references.
- [`artifacts/main/integrity_audit.json`](artifacts/main/integrity_audit.json) - release hashes and invariant checks.

### Scope

This is a controlled synthetic identification study, not evidence that DIR is universally superior in open-world assistants. The supported claim is narrower and more useful: when descriptive similarity is deliberately decoupled from decision utility, a matched decision-supervised retriever degrades far less; when the two are aligned, descriptive retrieval is preferable. Under abrupt rule drift, unconditional time decay helps only in the severe early-drift regime, motivating drift-gated retrieval rather than universal recency.

If you use this artifact, cite the metadata in [`CITATION.cff`](CITATION.cff).
