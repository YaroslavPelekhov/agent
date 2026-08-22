# Frozen research protocol

## Question

Under a fixed persistent-memory budget and a fixed runtime-context budget, does retrieving experiences by predicted decision impact become more valuable as descriptive similarity becomes less informative about the correct action?

## Controlled intervention

Each query has a surface topic `z`, a latent convention `r`, and a correct action `a=f(r)`. The mismatch parameter `alpha` changes only the probability that topic predicts convention:

- `alpha=0`: topic and convention are coupled;
- `alpha=1`: topic and convention are independently sampled;
- intermediate values probabilistically interpolate between these regimes.

All methods observe the same textual stream, feedback, FIFO bank of at most `B` earlier experiences, and `k=5` retrieved slots. Non-oracle methods never observe `r` or the correct action at decision time.

## Compared retrieval rules

- `semantic`: cosine similarity from the frozen base-transformer representation;
- `descriptive_xe`: a learned pair cross-encoder trained to detect shared surface topic;
- `decision`: the architecture-matched pair cross-encoder trained to predict whether the stored feedback action is correct for the query;
- `temporal_decision`: frozen DIR score plus development-selected exponential time decay;
- `random`, `recency`, and `no_memory`: diagnostic lower controls;
- `oracle`: diagnostic upper control using evaluator-only latent utility.

The two learned cross-encoders use the same base model, maximum length, number of training/validation examples, epochs, batch size, learning rate, and inference path. They differ only in the supervised target.

## Data partitions

| Partition | Seeds | Permitted use |
|---|---|---|
| Utility training | 3101 | fit DIR weights |
| Descriptive training | 3102 | fit matched descriptive weights |
| Decay development | 9001, 9007, 9011, 9013 | choose `tau` only |
| Evaluation | 101, 211, 307, 401, 503, 601, 701, 809, 907, 1009, 1103, 1201 | all reported outcomes |

Training examples use coded convention wording. Sequential evaluation uses held-out uncoded templates; the codenames do not occur in evaluated queries or stored experiences.

## Primary estimands

All estimands use accuracy aggregated within an evaluation seed.

1. `DIR - descriptive_xe` at `alpha=0`.
2. `DIR - descriptive_xe` at `alpha=1`.
3. Difference-in-differences: contrast 2 minus contrast 1.
4. The analogous three contrasts against frozen semantic cosine retrieval.

Uncertainty is a paired percentile bootstrap over the 12 evaluation-seed contrasts, 10,000 draws, fixed bootstrap seed `20260821`. Intervals are descriptive 95% uncertainty intervals; no multiplicity-adjusted binary significance claims are made.

## Secondary estimands

- Accuracy and regret across `B in {8,16,32,64}` at `alpha in {0,1}`.
- Correlation of each retrieval score with true pair utility and latent rule equality.
- Retrieved-action and retrieved-rule precision.
- Early post-drift accuracy after changing 25%, 50%, or 100% of conventions.
- `temporal_decision - decision` and `decision - recency` under complete drift.

## Decision rule and claim boundary

Evidence supports the proposed mechanism if the matched descriptive control is better or indistinguishable in the aligned regime, DIR is substantially better in the decoupled regime, and the score-utility diagnostics change in the corresponding direction. This identifies a failure of descriptive similarity in this controlled environment. It does not establish open-world generality, causal benefit from larger language models, or superiority under partial/noisy feedback.

## Deviations and retained choices

The strengthened release adds an architecture- and data-budget-matched descriptive cross-encoder and held-out evaluation wording. These were introduced before the final retained run. All displayed statistics and artifacts come from that single strengthened run; no earlier pilot result is mixed into the release.
