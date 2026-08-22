# Model and data cards

## Models

Two pair classifiers share `google/bert_uncased_L-2_H-128_A-2` (approximately 4.39M parameters) and a binary classification head.

| Field | Utility cross-encoder | Descriptive cross-encoder |
|---|---|---|
| Intended role | rank past experiences by usefulness for the current decision | matched learned baseline for descriptive similarity |
| Target | stored feedback action is correct for query | stored experience and query share surface topic |
| Train / validation examples | 12,000 / 2,000 | 12,000 / 2,000 |
| Epochs / batch size | 3 / 64 | 3 / 64 |
| Best held-out validation accuracy | 88.6% | 100.0% |
| Evaluation use | frozen pair scores only | frozen pair scores only |

Neither model is suitable for deployment, factual question answering, safety decisions, or user profiling. The checkpoints encode only a synthetic experimental task.

## Generated data

The environment emits short English project requests. A request combines one of eight surface topics with one of eight convention descriptions; the correct answer is one of four abstract tools. Feedback after each decision reveals the correct tool, and that experience enters a FIFO bank. Topic-convention coupling is the manipulated factor; a separate intervention changes a fraction of convention-action mappings midway through drift sessions.

The release contains 319,872 evaluated decision rows from 204 seed-condition configurations and eight methods. The data are synthetic, contain no personal data, and have no human subjects.

## Known limitations

- Language is templated and much cleaner than real interaction histories.
- Feedback is immediate, complete, and correct.
- The action space has only four abstract choices.
- Retrieval is evaluated with a fixed evidence aggregation policy, not a generative agent planner.
- Training and evaluation differ lexically but share the same latent generator and ontology.
- Twelve evaluation seeds tightly resolve the large interaction but not small near-zero contrasts.
- Rule drift occurs at a known experimental boundary; the agent is not given a production-quality drift detector.

## Ethical and misuse considerations

The main misuse risk is overclaiming: synthetic causal identification should not be presented as a deployment benchmark. Decision-impact memory can also amplify historical reward misspecification; in a deployed system, utility labels may encode undesirable behavior or stale policies. Monitoring, deletion, provenance, privacy filtering, and drift detection remain necessary even if retrieval accuracy improves.
