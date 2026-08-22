from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "semantic": "#2f6bba",
    "descriptive_xe": "#7b4ab5",
    "decision": "#d1495b",
    "temporal_decision": "#e58f29",
    "recency": "#5b8c5a",
    "random": "#888888",
    "oracle": "#222222",
    "no_memory": "#b7b7b7",
}

LABELS = {
    "semantic": "Semantic RAG",
    "descriptive_xe": "Matched descriptive XE",
    "decision": "DIR (ours)",
    "temporal_decision": "Time-aware DIR",
    "recency": "Recency",
    "random": "Random",
    "oracle": "Oracle",
    "no_memory": "No memory",
}


def _mean_se(frame: pd.DataFrame, x: str) -> pd.DataFrame:
    grouped = frame.groupby([x, "method"])["accuracy"]
    out = grouped.agg(["mean", "std", "count"]).reset_index()
    out["se"] = out["std"] / np.sqrt(out["count"])
    return out


def plot_mismatch(seed_summary: pd.DataFrame, output: Path) -> None:
    frame = seed_summary[seed_summary["experiment"] == "mismatch"]
    stats = _mean_se(frame, "mismatch")
    methods = [
        "semantic",
        "descriptive_xe",
        "decision",
        "temporal_decision",
        "recency",
        "random",
        "oracle",
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for method in methods:
        part = stats[stats.method == method].sort_values("mismatch")
        ax.plot(part.mismatch, part["mean"], marker="o", label=LABELS[method], color=COLORS[method])
        ax.fill_between(
            part.mismatch,
            part["mean"] - 1.96 * part.se,
            part["mean"] + 1.96 * part.se,
            alpha=0.14,
            color=COLORS[method],
        )
    ax.set(xlabel="Description–decision mismatch (α)", ylabel="Decision accuracy", ylim=(0.15, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_budget(seed_summary: pd.DataFrame, output: Path) -> None:
    frame = seed_summary[seed_summary["experiment"] == "budget"]
    methods = ["semantic", "descriptive_xe", "decision", "recency", "oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    for ax, mismatch in zip(axes, (0.0, 1.0), strict=True):
        stats = _mean_se(frame[frame.mismatch == mismatch], "budget")
        for method in methods:
            part = stats[stats.method == method].sort_values("budget")
            ax.plot(part.budget, part["mean"], marker="o", label=LABELS[method], color=COLORS[method])
            ax.fill_between(
                part.budget,
                part["mean"] - 1.96 * part.se,
                part["mean"] + 1.96 * part.se,
                alpha=0.14,
                color=COLORS[method],
            )
        ax.set_title("Aligned" if mismatch == 0 else "Misaligned")
        ax.set_xlabel("Persistent memory budget (episodes)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Decision accuracy")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_drift(seed_phase: pd.DataFrame, output: Path) -> None:
    frame = seed_phase[
        (seed_phase["experiment"] == "drift") & (seed_phase["phase"] == "post_early")
    ]
    stats = _mean_se(frame, "drift_fraction")
    methods = [
        "semantic",
        "descriptive_xe",
        "decision",
        "temporal_decision",
        "recency",
        "oracle",
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for method in methods:
        part = stats[stats.method == method].sort_values("drift_fraction")
        ax.plot(
            part.drift_fraction,
            part["mean"],
            marker="o",
            label=LABELS[method],
            color=COLORS[method],
        )
        ax.fill_between(
            part.drift_fraction,
            part["mean"] - 1.96 * part.se,
            part["mean"] + 1.96 * part.se,
            alpha=0.14,
            color=COLORS[method],
        )
    ax.set(
        xlabel="Fraction of conventions changed at midpoint",
        ylabel="Accuracy in first B post-drift steps",
        ylim=(0.1, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_diagnostics(diagnostics: pd.DataFrame, output: Path) -> None:
    frame = diagnostics[diagnostics.experiment == "mismatch"]
    stats = (
        frame.groupby(["mismatch", "score"])["utility_spearman"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    stats["se"] = stats["std"] / np.sqrt(stats["count"])
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for score in ("semantic", "descriptive_xe", "decision"):
        part = stats[stats.score == score].sort_values("mismatch")
        ax.plot(
            part.mismatch,
            part["mean"],
            marker="o",
            label={
                "semantic": "Cosine similarity",
                "descriptive_xe": "Matched descriptive score",
                "decision": "DIR utility score",
            }[score],
            color=COLORS[score],
        )
        ax.fill_between(
            part.mismatch,
            part["mean"] - 1.96 * part.se,
            part["mean"] + 1.96 * part.se,
            alpha=0.16,
            color=COLORS[score],
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Mismatch (α)", ylabel="Spearman(score, decision utility)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
