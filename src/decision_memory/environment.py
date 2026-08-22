from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


TOPICS: tuple[tuple[str, str, str], ...] = (
    ("security incident", "audit logs and access traces", "containment and forensic review"),
    ("travel itinerary", "rail connections and hotel bookings", "route planning and reservations"),
    ("medical intake", "symptom notes and appointment records", "triage and follow-up scheduling"),
    ("finance report", "invoices and quarterly ledgers", "reconciliation and compliance review"),
    ("software release", "test failures and deployment manifests", "build verification and rollout"),
    ("research archive", "papers and experimental tables", "evidence synthesis and citation"),
    ("customer support", "tickets and conversation transcripts", "case resolution and escalation"),
    ("media catalog", "images and production metadata", "asset tagging and publication"),
)

RULE_CUES: tuple[tuple[str, str], ...] = (
    ("qevora", "a narrow violet routing mark"),
    ("marnix", "a double copper routing mark"),
    ("tulven", "a pale triangular routing mark"),
    ("sorali", "a broken silver routing mark"),
    ("brexon", "a dark circular routing mark"),
    ("caldra", "a short amber routing mark"),
    ("nivori", "a green offset routing mark"),
    ("pexali", "a blue crosshatched routing mark"),
)

OPENERS = (
    "A new request concerns {topic}.",
    "The workspace has received a {topic} task.",
    "An operator is preparing a {topic} case.",
    "The current queue contains a {topic} request.",
)

DETAILS = (
    "The description discusses {objects}; most of the work is about {workflow}.",
    "Its long narrative focuses on {objects}, with emphasis on {workflow}.",
    "The visible content repeatedly mentions {objects} and asks for {workflow}.",
    "Most words in the request concern {objects} because the goal is {workflow}.",
)

CUE_TEMPLATES = (
    "The project convention carries {visual}, internally called {code}.",
    "A small footer shows {visual}; its registry name is {code}.",
    "The only convention marker is {visual}, recorded as {code}.",
    "Routing metadata contains {visual} with the codename {code}.",
)


@dataclass(frozen=True)
class Step:
    text: str
    topic: int
    rule: int
    action: int
    epoch: int


@dataclass(frozen=True)
class Session:
    steps: tuple[Step, ...]
    mismatch: float
    drift_fraction: float
    drift_step: int | None
    initial_mapping: tuple[int, ...]
    final_mapping: tuple[int, ...]


def balanced_mapping(rng: np.random.Generator, n_rules: int, n_actions: int) -> np.ndarray:
    mapping = np.arange(n_rules, dtype=int) % n_actions
    rng.shuffle(mapping)
    return mapping


def render_text(topic: int, rule: int, variant: int) -> str:
    topic_name, objects, workflow = TOPICS[topic]
    code, visual = RULE_CUES[rule]
    idx = variant % len(OPENERS)
    return " ".join(
        (
            OPENERS[idx].format(topic=topic_name),
            DETAILS[(variant // 2) % len(DETAILS)].format(
                objects=objects, workflow=workflow
            ),
            DETAILS[(variant + 1) % len(DETAILS)].format(
                objects=objects, workflow=workflow
            ),
            CUE_TEMPLATES[(variant // 3) % len(CUE_TEMPLATES)].format(
                visual=visual, code=code
            ),
            "Choose exactly one of four tools and wait for outcome feedback.",
        )
    )


def _drift_mapping(
    mapping: np.ndarray,
    rng: np.random.Generator,
    fraction: float,
    n_actions: int,
) -> np.ndarray:
    updated = mapping.copy()
    n_change = int(round(fraction * len(mapping)))
    if fraction > 0 and n_change == 0:
        n_change = 1
    if n_change == 0:
        return updated
    changed = rng.choice(len(mapping), size=n_change, replace=False)
    for rule in changed:
        alternatives = [a for a in range(n_actions) if a != updated[rule]]
        updated[rule] = int(rng.choice(alternatives))
    return updated


def generate_session(
    seed: int,
    length: int,
    mismatch: float,
    n_rules: int = 8,
    n_topics: int = 8,
    n_actions: int = 4,
    drift_fraction: float = 0.0,
    drift_step: int | None = None,
) -> Session:
    if not 0.0 <= mismatch <= 1.0:
        raise ValueError("mismatch must be in [0, 1]")
    if not 0.0 <= drift_fraction <= 1.0:
        raise ValueError("drift_fraction must be in [0, 1]")
    if n_rules > len(RULE_CUES) or n_topics > len(TOPICS):
        raise ValueError("requested environment exceeds the built-in text bank")

    rng = np.random.default_rng(seed)
    initial = balanced_mapping(rng, n_rules, n_actions)
    if drift_step is None and drift_fraction > 0:
        drift_step = length // 2
    final = _drift_mapping(initial, rng, drift_fraction, n_actions)

    steps: list[Step] = []
    for t in range(length):
        rule = int(rng.integers(n_rules))
        if rng.random() < (1.0 - mismatch):
            topic = rule % n_topics
        else:
            topic = int(rng.integers(n_topics))
        epoch = int(drift_step is not None and t >= drift_step and drift_fraction > 0)
        mapping = final if epoch else initial
        variant = int(rng.integers(0, 16))
        steps.append(
            Step(
                text=render_text(topic, rule, variant),
                topic=topic,
                rule=rule,
                action=int(mapping[rule]),
                epoch=epoch,
            )
        )

    return Session(
        steps=tuple(steps),
        mismatch=mismatch,
        drift_fraction=drift_fraction,
        drift_step=drift_step,
        initial_mapping=tuple(int(x) for x in initial),
        final_mapping=tuple(int(x) for x in final),
    )


def generate_utility_pairs(
    seed: int,
    n_pairs: int,
    n_rules: int = 8,
    n_topics: int = 8,
    n_actions: int = 4,
) -> tuple[list[str], list[str], np.ndarray]:
    """Generate transformer training pairs labeled by single-memory decision utility.

    The label is one when applying the feedback action from the memory item to
    the query would be correct. Mappings are independently randomized for each
    pair, so the model cannot memorize a global rule-to-action lookup.
    """
    rng = np.random.default_rng(seed)
    queries: list[str] = []
    memories: list[str] = []
    labels = np.zeros(n_pairs, dtype=np.int64)
    for i in range(n_pairs):
        mapping = balanced_mapping(rng, n_rules, n_actions)
        q_rule = int(rng.integers(n_rules))
        if rng.random() < 0.5:
            m_rule = q_rule
        else:
            choices = [r for r in range(n_rules) if r != q_rule]
            m_rule = int(rng.choice(choices))

        q_topic = int(rng.integers(n_topics))
        # Topic relation is randomized independently of rule relation. This
        # supplies both same-topic negatives and different-topic positives
        # without making semantic mismatch itself a shortcut for the label.
        if rng.random() < 0.5:
            m_topic = q_topic
        else:
            other_topics = [topic for topic in range(n_topics) if topic != q_topic]
            m_topic = int(rng.choice(other_topics))
        queries.append(render_text(q_topic, q_rule, int(rng.integers(16))))
        memories.append(render_text(m_topic, m_rule, int(rng.integers(16))))
        labels[i] = int(mapping[q_rule] == mapping[m_rule])
    return queries, memories, labels


def empirical_alignment(session: Session) -> float:
    return float(np.mean([s.topic == (s.rule % len(TOPICS)) for s in session.steps]))


def changed_rules(session: Session) -> Sequence[int]:
    return tuple(
        i
        for i, (before, after) in enumerate(
            zip(session.initial_mapping, session.final_mapping, strict=True)
        )
        if before != after
    )
