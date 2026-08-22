import numpy as np

from decision_memory.environment import generate_session
from decision_memory.memory import PairMatrices, build_pair_indices, evaluate_session


def test_pair_indices_never_leak_future_and_obey_budget():
    q, m = build_pair_indices(30, 7)
    assert all(memory < query for query, memory in zip(q, m, strict=True))
    assert all(query - memory <= 7 for query, memory in zip(q, m, strict=True))


def test_evaluation_obeys_runtime_budget():
    session = generate_session(3, 40, mismatch=1.0)
    rng = np.random.default_rng(3)
    semantic = np.full((40, 40), -np.inf, dtype=np.float32)
    decision = np.full((40, 40), -np.inf, dtype=np.float32)
    for t in range(40):
        semantic[t, :t] = rng.normal(size=t)
        decision[t, :t] = rng.uniform(size=t)
    rows, _ = evaluate_session(
        session,
        PairMatrices(semantic, semantic.copy(), decision),
        seed=3,
        budget=8,
        k=3,
        burn_in=8,
        decay_tau=8.0,
        experiment="test",
    )
    assert rows
    assert max(row["mean_age"] for row in rows if not np.isnan(row["mean_age"])) <= 8
    assert all(row["t"] >= 8 for row in rows)
