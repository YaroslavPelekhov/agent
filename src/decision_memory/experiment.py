from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from .environment import empirical_alignment, generate_session
from .memory import build_pair_indices, evaluate_session, make_pair_matrices
from .model import SemanticEncoder, score_pairs, train_or_load
from .plots import plot_budget, plot_diagnostics, plot_drift, plot_mismatch
from .statistics import interaction_difference, paired_method_difference


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_matrices(
    session,
    decision_model,
    decision_tokenizer,
    descriptive_model,
    descriptive_tokenizer,
    semantic_encoder,
    max_length,
    max_budget,
):
    texts = [s.text for s in session.steps]
    embeddings = semantic_encoder.encode(texts, max_length=max_length)
    pair_q, pair_m = build_pair_indices(len(texts), max_budget)
    decision_scores = score_pairs(
        decision_model,
        decision_tokenizer,
        [texts[i] for i in pair_q],
        [texts[i] for i in pair_m],
        max_length=max_length,
    )
    descriptive_scores = score_pairs(
        descriptive_model,
        descriptive_tokenizer,
        [texts[i] for i in pair_q],
        [texts[i] for i in pair_m],
        max_length=max_length,
    )
    return make_pair_matrices(
        embeddings, decision_scores, descriptive_scores, pair_q, pair_m
    )


def run_one(
    config,
    decision_model,
    decision_tokenizer,
    descriptive_model,
    descriptive_tokenizer,
    semantic_encoder,
    seed,
    mismatch,
    drift_fraction,
    budget,
    decay_tau,
    experiment,
    matrix_cache=None,
):
    drift_step = config["sequence_length"] // 2 if drift_fraction > 0 else None
    session = generate_session(
        seed=seed,
        length=config["sequence_length"],
        mismatch=mismatch,
        n_rules=config["n_rules"],
        n_topics=config["n_topics"],
        n_actions=config["n_actions"],
        drift_fraction=drift_fraction,
        drift_step=drift_step,
    )
    cache_key = (seed, mismatch, drift_fraction)
    if matrix_cache is not None and cache_key in matrix_cache:
        matrices = matrix_cache[cache_key]
    else:
        matrices = compute_matrices(
            session,
            decision_model,
            decision_tokenizer,
            descriptive_model,
            descriptive_tokenizer,
            semantic_encoder,
            config["max_length"],
            max(config["budget_grid"]),
        )
        if matrix_cache is not None:
            matrix_cache[cache_key] = matrices
    rows, diagnostics = evaluate_session(
        session,
        matrices,
        seed=seed,
        budget=budget,
        k=min(config["retrieval_k"], budget),
        burn_in=config["burn_in"],
        decay_tau=decay_tau,
        experiment=experiment,
    )
    for row in diagnostics:
        row["empirical_alignment"] = empirical_alignment(session)
    return rows, diagnostics


def calibrate_decay(
    config,
    decision_model,
    decision_tokenizer,
    descriptive_model,
    descriptive_tokenizer,
    semantic_encoder,
) -> tuple[float, list[dict]]:
    audit: list[dict] = []
    for seed in config["development_seeds"]:
        session = generate_session(
            seed=seed,
            length=config["sequence_length"],
            mismatch=1.0,
            drift_fraction=1.0,
            drift_step=config["sequence_length"] // 2,
        )
        matrices = compute_matrices(
            session,
            decision_model,
            decision_tokenizer,
            descriptive_model,
            descriptive_tokenizer,
            semantic_encoder,
            config["max_length"],
            max(config["budget_grid"]),
        )
        for tau in config["decay_candidates"]:
            rows, _ = evaluate_session(
                session,
                matrices,
                seed=seed,
                budget=config["memory_budget"],
                k=config["retrieval_k"],
                burn_in=config["burn_in"],
                decay_tau=tau,
                experiment="development_decay",
            )
            frame = pd.DataFrame(rows)
            score = frame[
                (frame.method == "temporal_decision") & (frame.phase == "post_early")
            ].correct.mean()
            audit.append({"seed": seed, "tau": tau, "post_early_accuracy": float(score)})
    summary = pd.DataFrame(audit).groupby("tau").post_early_accuracy.mean()
    best_tau = float(summary.idxmax())
    return best_tau, audit


def aggregate_and_analyze(config, raw: pd.DataFrame, diagnostics: pd.DataFrame, output_dir: Path):
    seed_summary = (
        raw.groupby(["experiment", "seed", "mismatch", "drift_fraction", "budget", "method"], as_index=False)
        .agg(accuracy=("correct", "mean"), regret=("regret", "mean"))
    )
    seed_phase = (
        raw.groupby(
            ["experiment", "seed", "mismatch", "drift_fraction", "budget", "method", "phase"],
            as_index=False,
        )
        .agg(accuracy=("correct", "mean"), regret=("regret", "mean"))
    )
    seed_summary.to_csv(output_dir / "seed_summary.csv", index=False)
    seed_phase.to_csv(output_dir / "seed_phase_summary.csv", index=False)

    draws = config["bootstrap_draws"]
    bootstrap_seed = config["bootstrap_seed"]
    tests = []
    for baseline_index, baseline in enumerate(("semantic", "descriptive_xe")):
        for mismatch in (0.0, 1.0):
            tests.append(
                paired_method_difference(
                    seed_summary,
                    "decision",
                    baseline,
                    {"experiment": "mismatch", "mismatch": mismatch},
                    draws,
                    bootstrap_seed + baseline_index * 100 + int(mismatch * 10),
                )
            )
        tests.append(
            interaction_difference(
                seed_summary,
                "decision",
                baseline,
                0.0,
                1.0,
                draws,
                bootstrap_seed + 21 + baseline_index * 100,
            )
        )
    post_early = seed_phase[
        (seed_phase.experiment == "drift") & (seed_phase.phase == "post_early")
    ]
    tests.append(
        paired_method_difference(
            post_early,
            "temporal_decision",
            "decision",
            {"experiment": "drift", "drift_fraction": 1.0},
            draws,
            bootstrap_seed + 31,
        )
    )
    tests.append(
        paired_method_difference(
            post_early,
            "decision",
            "recency",
            {"experiment": "drift", "drift_fraction": 1.0},
            draws,
            bootstrap_seed + 32,
        )
    )
    (output_dir / "hypothesis_tests.json").write_text(
        json.dumps(tests, indent=2), encoding="utf-8"
    )

    plot_mismatch(seed_summary, output_dir / "mismatch_accuracy.png")
    plot_budget(seed_summary, output_dir / "budget_frontier.png")
    plot_drift(seed_phase, output_dir / "drift_boundary.png")
    plot_diagnostics(diagnostics, output_dir / "retrieval_diagnostics.png")
    return seed_summary, seed_phase, tests


def environment_manifest(config, training_metrics, elapsed_seconds, decay_tau):
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        git_dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except Exception:
        git_commit = None
        git_dirty = None
    return {
        "config": config,
        "training": training_metrics,
        "selected_decay_tau": decay_tau,
        "elapsed_seconds": elapsed_seconds,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit_at_run_start": git_commit,
        "git_dirty_at_run": git_dirty,
    }


def run(config_path: Path, output_dir: Path, force_train: bool = False):
    started = time.time()
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir.parent / "model"
    decision_model, decision_tokenizer, utility_training = train_or_load(
        model_dir,
        base_model=config["base_model"],
        n_train=config["train_pairs"],
        n_validation=config["validation_pairs"],
        epochs=config["train_epochs"],
        batch_size=config["train_batch_size"],
        learning_rate=config["learning_rate"],
        max_length=config["max_length"],
        objective="utility",
        force=force_train,
    )
    descriptive_model, descriptive_tokenizer, descriptive_training = train_or_load(
        model_dir,
        base_model=config["base_model"],
        n_train=config["train_pairs"],
        n_validation=config["validation_pairs"],
        epochs=config["train_epochs"],
        batch_size=config["train_batch_size"],
        learning_rate=config["learning_rate"],
        max_length=config["max_length"],
        objective="descriptive",
        force=force_train,
    )
    semantic_encoder = SemanticEncoder(config["base_model"])
    decay_tau, decay_audit = calibrate_decay(
        config,
        decision_model,
        decision_tokenizer,
        descriptive_model,
        descriptive_tokenizer,
        semantic_encoder,
    )
    (output_dir / "decay_calibration.json").write_text(
        json.dumps({"selected_tau": decay_tau, "rows": decay_audit}, indent=2),
        encoding="utf-8",
    )

    all_rows: list[dict] = []
    all_diagnostics: list[dict] = []
    matrix_cache = {}
    total = (
        len(config["test_seeds"]) * len(config["mismatch_grid"])
        + len(config["test_seeds"]) * 2 * len(config["budget_grid"])
        + len(config["test_seeds"]) * len(config["drift_grid"])
    )
    done = 0
    for mismatch in config["mismatch_grid"]:
        for seed in config["test_seeds"]:
            rows, diag = run_one(
                config,
                decision_model,
                decision_tokenizer,
                descriptive_model,
                descriptive_tokenizer,
                semantic_encoder,
                seed,
                mismatch,
                0.0,
                config["memory_budget"],
                decay_tau,
                "mismatch",
                matrix_cache,
            )
            all_rows.extend(rows)
            all_diagnostics.extend(diag)
            done += 1
            print(f"[{done}/{total}] mismatch={mismatch} seed={seed}", flush=True)

    for mismatch in (0.0, 1.0):
        for budget in config["budget_grid"]:
            for seed in config["test_seeds"]:
                rows, diag = run_one(
                    config,
                    decision_model,
                    decision_tokenizer,
                    descriptive_model,
                    descriptive_tokenizer,
                    semantic_encoder,
                    seed,
                    mismatch,
                    0.0,
                    budget,
                    decay_tau,
                    "budget",
                    matrix_cache,
                )
                all_rows.extend(rows)
                all_diagnostics.extend(diag)
                done += 1
                print(f"[{done}/{total}] budget={budget} mismatch={mismatch} seed={seed}", flush=True)

    for drift in config["drift_grid"]:
        for seed in config["test_seeds"]:
            rows, diag = run_one(
                config,
                decision_model,
                decision_tokenizer,
                descriptive_model,
                descriptive_tokenizer,
                semantic_encoder,
                seed,
                1.0,
                drift,
                config["memory_budget"],
                decay_tau,
                "drift",
                matrix_cache,
            )
            all_rows.extend(rows)
            all_diagnostics.extend(diag)
            done += 1
            print(f"[{done}/{total}] drift={drift} seed={seed}", flush=True)

    raw = pd.DataFrame(all_rows)
    diagnostics = pd.DataFrame(all_diagnostics)
    raw.to_csv(output_dir / "episode_results.csv", index=False)
    diagnostics.to_csv(output_dir / "diagnostics.csv", index=False)
    _, _, tests = aggregate_and_analyze(config, raw, diagnostics, output_dir)
    manifest = environment_manifest(
        config,
        {"utility": utility_training, "descriptive": descriptive_training},
        time.time() - started,
        decay_tau,
    )
    manifest["hypothesis_tests"] = tests
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/main"))
    parser.add_argument("--force-train", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(args.config, args.output, args.force_train)


if __name__ == "__main__":
    main()
