from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from scipy.stats import spearmanr

from .environment import Session


METHODS = (
    "no_memory",
    "random",
    "recency",
    "semantic",
    "descriptive_xe",
    "decision",
    "temporal_decision",
    "oracle",
)


@dataclass(frozen=True)
class PairMatrices:
    semantic: np.ndarray
    descriptive: np.ndarray
    decision: np.ndarray


def build_pair_indices(length: int, max_budget: int) -> tuple[list[int], list[int]]:
    queries: list[int] = []
    memories: list[int] = []
    for q in range(length):
        for m in range(max(0, q - max_budget), q):
            queries.append(q)
            memories.append(m)
    return queries, memories


def make_pair_matrices(
    semantic_embeddings: np.ndarray,
    decision_scores: np.ndarray,
    descriptive_scores: np.ndarray,
    pair_queries: list[int],
    pair_memories: list[int],
) -> PairMatrices:
    n = len(semantic_embeddings)
    semantic = np.full((n, n), -np.inf, dtype=np.float32)
    descriptive = np.full((n, n), -np.inf, dtype=np.float32)
    decision = np.full((n, n), -np.inf, dtype=np.float32)
    sims = np.sum(
        semantic_embeddings[np.asarray(pair_queries)]
        * semantic_embeddings[np.asarray(pair_memories)],
        axis=1,
    )
    semantic[pair_queries, pair_memories] = sims
    descriptive[pair_queries, pair_memories] = descriptive_scores
    decision[pair_queries, pair_memories] = decision_scores
    return PairMatrices(
        semantic=semantic, descriptive=descriptive, decision=decision
    )


def _top_k(indices: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    if len(indices) <= k:
        order = np.argsort(scores)[::-1]
        return indices[order]
    chosen = np.argpartition(scores, -k)[-k:]
    order = chosen[np.argsort(scores[chosen])[::-1]]
    return indices[order]


def _weighted_vote(actions: np.ndarray, weights: np.ndarray, n_actions: int) -> int:
    totals = np.bincount(actions, weights=weights, minlength=n_actions)
    return int(np.argmax(totals))


def _select(
    method: str,
    t: int,
    candidates: np.ndarray,
    matrices: PairMatrices,
    k: int,
    decay_tau: float,
    rng: np.random.Generator,
    feedback_actions: np.ndarray,
    current_action: int,
) -> tuple[np.ndarray, np.ndarray]:
    ages = t - candidates
    if method == "random":
        selected = rng.choice(candidates, size=min(k, len(candidates)), replace=False)
        return selected, np.ones(len(selected), dtype=float)
    if method == "recency":
        selected = candidates[-k:][::-1]
        return selected, np.exp(-(t - selected) / 8.0)
    if method == "semantic":
        raw = matrices.semantic[t, candidates]
        selected = _top_k(candidates, raw, k)
        weights = np.exp((matrices.semantic[t, selected] - np.max(matrices.semantic[t, selected])) / 0.08)
        return selected, weights
    if method == "descriptive_xe":
        raw = matrices.descriptive[t, candidates]
        selected = _top_k(candidates, raw, k)
        return selected, np.clip(matrices.descriptive[t, selected], 1e-4, 1.0)
    if method == "decision":
        raw = matrices.decision[t, candidates]
        selected = _top_k(candidates, raw, k)
        return selected, np.clip(matrices.decision[t, selected], 1e-4, 1.0)
    if method == "temporal_decision":
        prob = np.clip(matrices.decision[t, candidates], 1e-5, 1 - 1e-5)
        raw = logit(prob) - ages / decay_tau
        selected = _top_k(candidates, raw, k)
        weights = np.clip(matrices.decision[t, selected], 1e-4, 1.0) * np.exp(
            -(t - selected) / decay_tau
        )
        return selected, weights
    if method == "oracle":
        raw = (feedback_actions[candidates] == current_action).astype(float) - ages * 1e-6
        selected = _top_k(candidates, raw, k)
        return selected, np.clip(raw[np.searchsorted(candidates, selected)], 1e-4, None)
    raise ValueError(f"unknown method: {method}")


def evaluate_session(
    session: Session,
    matrices: PairMatrices,
    seed: int,
    budget: int,
    k: int,
    burn_in: int,
    decay_tau: float,
    experiment: str,
) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed + 55_001)
    actions = np.asarray([s.action for s in session.steps], dtype=int)
    rules = np.asarray([s.rule for s in session.steps], dtype=int)
    rows: list[dict] = []

    for t in range(burn_in, len(session.steps)):
        candidates = np.arange(max(0, t - budget), t, dtype=int)
        for method in METHODS:
            if method == "no_memory":
                prediction = 0
                selected = np.empty(0, dtype=int)
                weights = np.empty(0, dtype=float)
            else:
                selected, weights = _select(
                    method,
                    t,
                    candidates,
                    matrices,
                    k,
                    decay_tau,
                    rng,
                    actions,
                    actions[t],
                )
                prediction = _weighted_vote(actions[selected], weights, 4)

            drift_step = session.drift_step
            if drift_step is None or session.drift_fraction == 0:
                phase = "stationary"
                since_drift = -1
            elif t < drift_step:
                phase = "pre"
                since_drift = t - drift_step
            elif t < drift_step + budget:
                phase = "post_early"
                since_drift = t - drift_step
            else:
                phase = "post_late"
                since_drift = t - drift_step
            rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "mismatch": session.mismatch,
                    "drift_fraction": session.drift_fraction,
                    "budget": budget,
                    "k": k,
                    "method": method,
                    "t": t,
                    "phase": phase,
                    "since_drift": since_drift,
                    "correct": int(prediction == actions[t]),
                    "regret": int(prediction != actions[t]),
                    "retrieval_rule_precision": (
                        float(np.mean(rules[selected] == rules[t])) if len(selected) else np.nan
                    ),
                    "retrieval_action_precision": (
                        float(np.mean(actions[selected] == actions[t])) if len(selected) else np.nan
                    ),
                    "mean_age": float(np.mean(t - selected)) if len(selected) else np.nan,
                }
            )

    diagnostics: list[dict] = []
    all_sem: list[float] = []
    all_dec: list[float] = []
    all_desc: list[float] = []
    all_utility: list[int] = []
    all_same_rule: list[int] = []
    for t in range(burn_in, len(session.steps)):
        candidates = np.arange(max(0, t - budget), t, dtype=int)
        all_sem.extend(matrices.semantic[t, candidates].tolist())
        all_dec.extend(matrices.decision[t, candidates].tolist())
        all_desc.extend(matrices.descriptive[t, candidates].tolist())
        all_utility.extend((actions[candidates] == actions[t]).astype(int).tolist())
        all_same_rule.extend((rules[candidates] == rules[t]).astype(int).tolist())
    for score_name, scores in (
        ("semantic", all_sem),
        ("descriptive_xe", all_desc),
        ("decision", all_dec),
    ):
        utility_rho = spearmanr(scores, all_utility).statistic
        rule_rho = spearmanr(scores, all_same_rule).statistic
        diagnostics.append(
            {
                "experiment": experiment,
                "seed": seed,
                "mismatch": session.mismatch,
                "drift_fraction": session.drift_fraction,
                "budget": budget,
                "score": score_name,
                "utility_spearman": float(utility_rho),
                "rule_spearman": float(rule_rho),
            }
        )
    return rows, diagnostics
