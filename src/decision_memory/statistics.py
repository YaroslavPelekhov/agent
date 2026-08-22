from __future__ import annotations

import numpy as np
import pandas as pd


def paired_bootstrap(values: np.ndarray, draws: int, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "n_pairs": int(len(values)),
    }


def paired_method_difference(
    seed_summary: pd.DataFrame,
    method_a: str,
    method_b: str,
    filters: dict,
    draws: int,
    seed: int,
) -> dict:
    frame = seed_summary.copy()
    for column, value in filters.items():
        frame = frame[frame[column] == value]
    pivot = frame.pivot(index="seed", columns="method", values="accuracy")
    delta = (pivot[method_a] - pivot[method_b]).dropna().to_numpy()
    result = paired_bootstrap(delta, draws, seed)
    result.update({"method_a": method_a, "method_b": method_b, **filters})
    return result


def interaction_difference(
    seed_summary: pd.DataFrame,
    method_a: str,
    method_b: str,
    low_mismatch: float,
    high_mismatch: float,
    draws: int,
    seed: int,
) -> dict:
    frame = seed_summary[seed_summary["experiment"] == "mismatch"]
    pivot = frame.pivot_table(index="seed", columns=["mismatch", "method"], values="accuracy")
    delta_low = pivot[(low_mismatch, method_a)] - pivot[(low_mismatch, method_b)]
    delta_high = pivot[(high_mismatch, method_a)] - pivot[(high_mismatch, method_b)]
    values = (delta_high - delta_low).dropna().to_numpy()
    result = paired_bootstrap(values, draws, seed)
    result.update(
        {
            "contrast": "difference_in_differences",
            "method_a": method_a,
            "method_b": method_b,
            "low_mismatch": low_mismatch,
            "high_mismatch": high_mismatch,
        }
    )
    return result

