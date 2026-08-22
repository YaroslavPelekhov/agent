import numpy as np

from decision_memory.environment import (
    changed_rules,
    empirical_alignment,
    generate_session,
    generate_utility_pairs,
)


def test_generation_is_deterministic():
    a = generate_session(7, 50, mismatch=0.4)
    b = generate_session(7, 50, mismatch=0.4)
    assert a == b


def test_mismatch_controls_alignment():
    aligned = generate_session(11, 5000, mismatch=0.0)
    mismatched = generate_session(11, 5000, mismatch=1.0)
    assert empirical_alignment(aligned) == 1.0
    assert abs(empirical_alignment(mismatched) - 1 / 8) < 0.03


def test_drift_changes_requested_rules():
    session = generate_session(13, 100, mismatch=1.0, drift_fraction=0.5)
    assert len(changed_rules(session)) == 4
    assert session.drift_step == 50


def test_training_topic_relation_is_not_a_label_shortcut():
    queries, memories, labels = generate_utility_pairs(19, 4000)
    topic_names = [topic[0] for topic in __import__("decision_memory.environment", fromlist=["TOPICS"]).TOPICS]

    def topic_of(text):
        return next(i for i, name in enumerate(topic_names) if name in text)

    same_topic = np.asarray(
        [topic_of(q) == topic_of(m) for q, m in zip(queries, memories, strict=True)]
    )
    # The utility-label rate must be invariant to topic match up to sampling noise.
    assert abs(labels[same_topic].mean() - labels[~same_topic].mean()) < 0.04
