# When Similarity Misleads

## Decision-impact retrieval for budgeted lifelong agents

**Yaroslav Pelekhov**

Research artifact, strengthened release 0.2.0, 22 August 2026

## Abstract

Long-running agents must compress interaction histories into a small set of memories. Most retrieval systems rank the past by descriptive similarity, although the operational target is whether an experience improves the current decision. We isolate this distinction in a controlled sequential text environment whose single intervention continuously decouples surface topic from the convention that determines the correct action. We compare a 4.39M-parameter Decision-Impact Retrieval (DIR) cross-encoder with both frozen semantic cosine retrieval and an architecture-, data-, and compute-matched descriptive cross-encoder. All methods share the same FIFO bank, five retrieved context slots, evidence aggregation rule, and held-out sessions; evaluated wording is disjoint from training templates.

In the aligned regime, the matched descriptive model outperforms DIR by 6.5 percentage points (95% paired bootstrap CI [5.0, 8.1]). Under maximal semantic-utility mismatch, DIR outperforms it by 61.1 points [58.9, 63.2], yielding a 67.7-point difference-in-differences [65.5, 69.7]. A corresponding mechanism reversal appears in score-utility correlations and retrieved-rule precision. Increasing memory capacity does not rescue the mismatched descriptive objective. Under abrupt rule drift, time decay helps during severe early drift but harms under mild or late drift, showing that utility is regime-conditional rather than timeless. The retained artifact contains 319,872 evaluated decisions, disjoint training/development/evaluation partitions, paired seed-level uncertainty, model weights, and a passing hash-based integrity audit.

## 1. Research question

A memory system can optimize at least two notions of relevance:

1. **Descriptive relevance:** does the stored episode resemble the query?
2. **Decision relevance:** would the feedback in the stored episode support the correct action now?

These notions coincide in many benchmarks. That makes it difficult to know whether semantic retrieval succeeds because semantic geometry is intrinsically appropriate or because the benchmark quietly aligns description with utility. This study manipulates that alignment directly while holding memory and model resources fixed.

The primary hypothesis is an interaction, not a universal ranking. DIR should have no advantage when topic predicts the useful convention, but should degrade more slowly as topic and utility are decoupled. A strong descriptive baseline should win in the aligned regime; observing that reversal is evidence that the comparison is not stacked in favor of DIR.

## 2. Controlled sequential environment

Each timestep emits a short English request with three relevant variables:

- surface topic `z` in eight categories;
- latent project convention `r` in eight categories;
- correct action `a=f(r)` among four abstract tools.

The mismatch parameter `alpha` intervenes on topic-convention coupling. At `alpha=0`, topic uniquely predicts convention. At `alpha=1`, topic and convention are independently sampled. Intermediate values probabilistically mix the coupled and independent generators. The action mapping, text length, ontology size, bank policy, retrieval slots, and evaluation policy remain unchanged.

After acting, the agent receives the correct tool as feedback. The complete textual experience enters a FIFO bank of at most `B` prior items. At the next query, a method may place exactly `k=5` items into runtime context. Only the oracle sees evaluator-side latent utility; every tested retriever uses observable text and stored feedback.

To reduce lexical leakage, model-development pairs use coded convention descriptions. All sequential evaluation sessions use different, uncoded natural-language templates; training codenames never appear in retained test queries or memories.

## 3. Methods and fair controls

### 3.1 Decision-Impact Retrieval

DIR scores a memory-query pair with a binary BERT cross-encoder. The target equals one if applying the stored feedback action to the query would be correct. The score therefore estimates pairwise action transfer rather than textual resemblance. The retriever selects the highest-scoring five bank items.

### 3.2 Matched descriptive cross-encoder

The central control uses the same BERT checkpoint and classification head, 12,000 training pairs, 2,000 validation pairs, three epochs, batch size 64, learning rate, maximum sequence length, optimizer family, and inference code. Its target is whether the pair shares a surface topic. Best held-out validation accuracy is 100.0%, compared with 88.6% for the harder utility objective. This baseline tests the retrieval objective while matching learnable capacity.

### 3.3 Additional baselines

- **Semantic cosine:** cosine similarity between frozen base-transformer representations.
- **Recency:** the five newest experiences.
- **Random:** five bank items under a deterministic seeded draw.
- **Temporal DIR:** DIR plus exponential time decay with `tau=8`, selected on development seeds only.
- **No memory:** chance-like action prior without retrieved evidence.
- **Oracle:** top items by evaluator-only action utility, used solely as a ceiling.

All non-oracle memory methods share the same bank and evidence-weighted action policy. No method receives extra context slots.

## 4. Protocol and statistics

The retained evaluation crosses 12 held-out seeds with five mismatch values, two mismatch endpoints across four budgets, and four drift settings. After a 24-step burn-in, 196 decisions per configuration and method are scored. The complete artifact has:

`204 configurations x 8 methods x 196 decisions = 319,872 rows`.

The independent unit is a session seed. Accuracy is first aggregated within each seed-condition-method cell. Contrasts are paired within seed; 95% percentile intervals resample 12 seed-wise differences with 10,000 bootstrap draws and a frozen bootstrap seed. Timesteps are not treated as independent observations.

Training seeds (`3101`, `3102`), temporal-decay development seeds (`9001, 9007, 9011, 9013`), and the 12 evaluation seeds are disjoint. All results below come from a single retained strengthened run. The protocol and claim boundary are separately recorded in `PROTOCOL.md`.

## 5. Primary result: a controlled reversal

![Accuracy as semantic-utility mismatch increases](artifacts/main/mismatch_accuracy.png)

Mean accuracy at `B=32`, `k=5`:

| Mismatch `alpha` | Descriptive XE | Semantic cosine | DIR | Temporal DIR |
|---:|---:|---:|---:|---:|
| 0.00 | **98.9%** | 92.2% | 92.3% | 75.9% |
| 0.25 | 75.6% | 71.4% | **91.2%** | 73.1% |
| 0.50 | 50.0% | 48.6% | **88.7%** | 72.0% |
| 0.75 | 30.4% | 31.2% | **86.1%** | 72.1% |
| 1.00 | 26.1% | 25.7% | **87.2%** | 70.2% |

The architecture-matched control creates the most informative comparison:

| Paired contrast | Estimate | 95% CI |
|---|---:|---:|
| DIR - descriptive XE at `alpha=0` | -6.5 pp | [-8.1, -5.0] |
| DIR - descriptive XE at `alpha=1` | +61.1 pp | [+58.9, +63.2] |
| Difference-in-differences | **+67.7 pp** | **[+65.5, +69.7]** |

Against frozen semantic cosine, DIR is indistinguishable at `alpha=0` (+0.2 pp [-1.7, +2.1]) and better by 61.6 pp [59.5, 63.6] at `alpha=1`; the interaction is +61.4 pp [59.1, 63.8]. The result therefore survives both a conventional semantic baseline and a stronger, deliberately matched learned descriptive comparator.

## 6. Mechanism checks

![Retrieval mechanism diagnostics](artifacts/main/retrieval_diagnostics.png)

The result should be accompanied by a change in the quality of retrieved evidence, not only end accuracy. That prediction is observed.

| Regime | Score | Utility Spearman | Rule Spearman | Retrieved rule precision | Retrieved action precision |
|---|---|---:|---:|---:|---:|
| `alpha=0` | DIR | 0.356 | 0.533 | 0.723 | 0.763 |
| `alpha=0` | Descriptive XE | 0.370 | 0.569 | 0.725 | 0.771 |
| `alpha=0` | Semantic cosine | 0.383 | 0.568 | 0.723 | 0.776 |
| `alpha=1` | DIR | **0.317** | **0.489** | **0.630** | **0.682** |
| `alpha=1` | Descriptive XE | 0.015 | 0.016 | 0.131 | 0.261 |
| `alpha=1` | Semantic cosine | 0.022 | 0.026 | 0.134 | 0.260 |

At alignment, all scores recover useful structure, and the more direct descriptive objective retrieves especially clean topic matches. At full mismatch, both descriptive scores become nearly uncorrelated with utility and latent rule identity. DIR retains substantial correlation and selects memories whose actions transfer. This mediator pattern is consistent with the proposed retrieval mechanism.

## 7. Memory capacity is not a substitute for relevance

![Budget frontier](artifacts/main/budget_frontier.png)

| Mismatch | Budget | Descriptive XE | Semantic cosine | DIR | Oracle |
|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 69.7% | 47.3% | 54.1% | 89.5% |
| 0 | 16 | 90.6% | 71.6% | 73.9% | 98.8% |
| 0 | 32 | 98.9% | 92.2% | 92.3% | 100.0% |
| 0 | 64 | 99.9% | 98.7% | 98.8% | 100.0% |
| 1 | 8 | 27.2% | 26.9% | 51.1% | 89.9% |
| 1 | 16 | 25.0% | 28.2% | 68.9% | 99.2% |
| 1 | 32 | 26.1% | 25.7% | 87.2% | 100.0% |
| 1 | 64 | 25.8% | 27.7% | 93.1% | 100.0% |

In the aligned regime, capacity benefits all informative retrieval rules. Under full mismatch, descriptive retrieval stays near the four-action chance level even as its candidate bank grows eightfold. DIR uses the larger bank productively, rising from 51.1% to 93.1%. More stored experience cannot repair a ranking objective that is systematically unrelated to action utility.

## 8. Boundary condition: decision utility becomes stale

The mismatch experiment is stationary. A second intervention changes 25%, 50%, or 100% of convention-action mappings at mid-session. We evaluate the first `B=32` post-change decisions, when obsolete and current evidence coexist.

![Early and late performance after rule drift](artifacts/main/drift_boundary.png)

| Changed rules | DIR early | Temporal DIR early | Descriptive XE early | Recency early |
|---:|---:|---:|---:|---:|
| 25% | **82.8%** | 70.3% | 33.6% | 35.9% |
| 50% | 65.6% | **67.4%** | 34.1% | 38.5% |
| 100% | 44.5% | **56.0%** | 33.1% | 33.9% |

At complete drift, temporal decay improves early performance over ordinary DIR by 11.5 points [6.5, 17.2]; ordinary DIR still exceeds recency by 10.7 points [3.4, 18.0]. Yet decay harms at 25% drift and remains worse after the bank refills: under complete late drift, DIR recovers to 88.4% while temporal DIR reaches 71.4%. The defensible conclusion is not "always decay old memories." It is that decision relevance should be conditioned on regime validity, ideally with an explicit drift signal or adaptive hazard model.

## 9. Alternative explanations

### Model capacity

Closed by the matched cross-encoder: architecture, pair count, epochs, input length, and inference route are controlled. Only the learning target differs.

### Lexical memorization

Reduced by held-out evaluation wording. The evaluation ontology is still generated by the same latent process, so this is lexical transfer rather than open-domain generalization.

### More useful information for DIR

DIR intentionally uses decision-supervised labels. The claim concerns the value of that objective, not an unsupervised emergence claim. In real systems, utility labels may be sparse, delayed, biased, or unavailable.

### Correlated observations

Addressed by using session seed, not timestep, as the resampling unit. With only 12 seeds, very small effects remain imprecise even though the primary interaction is large and consistent.

### Evaluator leakage

Latent rule identity and current correct action are used to generate labels during model development and to score outcomes. At evaluation, they are unavailable to all non-oracle retrievers. Tests assert causal retrieval, bank bounds, and held-out codenames.

## 10. Limitations and non-claims

1. The environment is synthetic, with eight topics, eight conventions, and four actions.
2. Feedback is immediate, complete, and correct.
3. Text is templated and ontology-preserving despite the lexical holdout.
4. A fixed evidence aggregation policy isolates retrieval; a generative planner may introduce additional failure modes.
5. The study does not measure privacy, deletion, adversarial memories, latency at production scale, or long-horizon compounding error.
6. The drift boundary is controlled and known to the evaluator; no deployable drift detector is supplied.
7. The result identifies when semantic similarity fails in this environment. It does not imply universal superiority of utility retrieval for real assistants.

## 11. Implications for lifelong-agent memory

The evidence suggests a practical separation of responsibilities:

- store provenance-rich experiences rather than irreversible summaries alone;
- retrieve on predicted action transfer when descriptive similarity is weakly aligned with outcomes;
- preserve a descriptive retriever because it is superior when alignment is strong;
- monitor score disagreement or outcome residuals as potential mismatch signals;
- gate recency or decay on inferred regime change instead of applying a universal age penalty;
- evaluate memory with interaction tests that deliberately vary description-utility alignment.

A production design would therefore use a mixture of descriptive and decision-impact scores with an adaptive gate, calibrated on observed outcome feedback and guarded against reward misspecification.

## 12. Claim-to-evidence map

| Claim | Direct evidence | Boundary |
|---|---|---|
| DIR degrades less under semantic-utility mismatch | paired endpoint contrasts and difference-in-differences | controlled synthetic sessions |
| Effect is not explained by a learnable-vs-frozen comparison | matched descriptive cross-encoder | same architecture and data budget, different targets |
| Retrieval quality mediates accuracy | score correlations and retrieved rule/action precision | evaluator-known diagnostic variables |
| Larger banks do not repair a mismatched objective | budget frontier | `B=8...64`, `k=5` |
| Time decay helps severe early drift | paired full-drift contrast | harms mild and late regimes |
| Retained evidence is internally complete | integrity audit and SHA-256 manifest | integrity is not external replication |

## 13. Reproducibility

The exact configuration, cross-encoder weights, training histories, every evaluated decision, seed-level summaries, paired tests, mechanism diagnostics, runtime manifest, figures, and hashes are retained in the repository. `REPRODUCIBILITY.md` gives exact commands; `PROTOCOL.md` declares estimands and partitions; `CARDS.md` records intended use and limitations. The integrity audit passes all nine invariants.

## Conclusion

Similarity is useful only to the extent that the geometry of description tracks the geometry of consequence. When that relationship is experimentally broken, even a perfectly trained descriptive cross-encoder retrieves the wrong past with high confidence. A decision-impact objective preserves action-relevant structure and converts additional memory into better decisions. But decision impact itself becomes stale after regime change. Lifelong memory should therefore be utility-aware, provenance-preserving, and explicitly conditional on the current regime.

## References

1. Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*.
2. Karpukhin, V. et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. *EMNLP*.
3. Sukhbaatar, S. et al. (2015). End-To-End Memory Networks. *NeurIPS*.
4. Kirkpatrick, J. et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*.
5. Bifet, A. and Gavalda, R. (2007). Learning from Time-Changing Data with Adaptive Windowing. *SDM*.
