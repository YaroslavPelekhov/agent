"""Integrity audit for retained experiment artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .memory import METHODS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(config_path: Path, artifact_dir: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw_path = artifact_dir / "episode_results.csv"
    raw = pd.read_csv(raw_path)
    key = ["experiment", "seed", "mismatch", "drift_fraction", "budget", "method", "t"]

    expected_configs = len(config["test_seeds"]) * (
        len(config["mismatch_grid"])
        + 2 * len(config["budget_grid"])
        + len(config["drift_grid"])
    )
    evaluated_steps = config["sequence_length"] - config["burn_in"]
    expected_rows = expected_configs * len(METHODS) * evaluated_steps
    config_key = ["experiment", "seed", "mismatch", "drift_fraction", "budget"]

    checks = {
        "row_count": len(raw) == expected_rows,
        "unique_row_keys": not raw.duplicated(key).any(),
        "configuration_count": raw.groupby(config_key).ngroups == expected_configs,
        "method_set": set(raw.method.unique()) == set(METHODS),
        "rows_per_method_configuration": bool(
            (raw.groupby(config_key + ["method"]).size() == evaluated_steps).all()
        ),
        "time_bounds": bool(
            raw.t.between(config["burn_in"], config["sequence_length"] - 1).all()
        ),
        "binary_outcomes": set(raw.correct.unique()) <= {0, 1},
        "budget_respected": bool(
            (raw.mean_age.dropna() <= raw.loc[raw.mean_age.notna(), "budget"]).all()
        ),
        "seed_partitions_disjoint": not (
            set(config["test_seeds"]) & set(config["development_seeds"])
        ),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"integrity audit failed: {failed}")

    files = [
        config_path,
        raw_path,
        artifact_dir / "seed_summary.csv",
        artifact_dir / "seed_phase_summary.csv",
        artifact_dir / "diagnostics.csv",
        artifact_dir / "hypothesis_tests.json",
        artifact_dir / "run_manifest.json",
        artifact_dir.parent / "model" / "utility_cross_encoder.pt",
        artifact_dir.parent / "model" / "descriptive_cross_encoder.pt",
        artifact_dir.parent / "model" / "training_metrics_utility.json",
        artifact_dir.parent / "model" / "training_metrics_descriptive.json",
    ]
    return {
        "status": "pass",
        "checks": checks,
        "expected_configurations": expected_configs,
        "expected_rows": expected_rows,
        "observed_rows": len(raw),
        "evaluated_steps_per_configuration": evaluated_steps,
        "methods": list(METHODS),
        "sha256": {str(path): sha256(path) for path in files},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/main"))
    args = parser.parse_args()
    result = audit(args.config, args.artifacts)
    output = args.artifacts / "integrity_audit.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
