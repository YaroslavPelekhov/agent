import numpy as np

from decision_memory.environment import (
    changed_rules,
    empirical_alignment,
    generate_descriptive_pairs,
    generate_session,
    generate_utility_pairs,
    render_text,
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


def test_matched_descriptive_objective_uses_identical_pair_budget():
    utility_q, utility_m, utility_y = generate_utility_pairs(23, 250)
    desc_q, desc_m, desc_y = generate_descriptive_pairs(23, 250)
    assert utility_q == desc_q
    assert utility_m == desc_m
    assert len(utility_y) == len(desc_y) == 250


def test_evaluation_wording_holds_out_internal_codenames():
    training_text = render_text(0, 0, 0, split="train")
    evaluation_text = render_text(0, 0, 0, split="eval")
    assert "qevora" in training_text
    assert "qevora" not in evaluation_text
    assert training_text != evaluation_text
