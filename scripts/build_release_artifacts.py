"""Derive publication tables from retained seed-level evidence."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "main"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    seed = pd.read_csv(ART / "seed_summary.csv")
    phase = pd.read_csv(ART / "seed_phase_summary.csv")
    diag = pd.read_csv(ART / "diagnostics.csv")

    headline = (
        seed.query("experiment == 'mismatch' and budget == 32")
        .groupby(["mismatch", "method"], as_index=False)[["accuracy", "regret"]]
        .mean()
    )
    headline.to_csv(ART / "headline_results.csv", index=False)

    mechanism = (
        diag.query("experiment == 'mismatch'")
        .groupby(["mismatch", "score"], as_index=False)[
            ["utility_spearman", "rule_spearman", "empirical_alignment"]
        ]
        .mean()
    )
    mechanism.to_csv(ART / "mechanism_results.csv", index=False)

    drift = (
        phase.query("experiment == 'drift'")
        .groupby(["drift_fraction", "method", "phase"], as_index=False)[
            ["accuracy", "regret"]
        ]
        .mean()
    )
    drift.to_csv(ART / "drift_results.csv", index=False)

    checks = json.loads((ART / "integrity_audit.json").read_text(encoding="utf-8"))
    release = {
        "title": "When Similarity Misleads",
        "status": "camera-ready research artifact",
        "integrity_status": checks["status"],
        "evaluated_rows": checks["observed_rows"],
        "independent_test_seeds": int(seed["seed"].nunique()),
        "methods": checks["methods"],
        "primary_evidence": "artifacts/main/hypothesis_tests.json",
        "generated_tables": [
            "artifacts/main/headline_results.csv",
            "artifacts/main/mechanism_results.csv",
            "artifacts/main/drift_results.csv",
        ],
    }
    report = ROOT / "output" / "pdf" / "decision_impact_memory_report.pdf"
    if report.exists():
        release["camera_ready_report"] = {
            "path": str(report.relative_to(ROOT)).replace("\\", "/"),
            "bytes": report.stat().st_size,
            "sha256": sha256(report),
        }
    (ART / "release_manifest.json").write_text(
        json.dumps(release, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
