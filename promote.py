"""Model promotion gate comparing candidate model metrics against production."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def evaluate_and_promote(
    candidate_model_path: str | Path = "models/candidate_model.joblib",
    candidate_meta_path: str | Path = "models/candidate_meta.json",
    prod_model_path: str | Path = "models/production_model.joblib",
    prod_meta_path: str | Path = "models/prod_meta.json",
    min_accuracy: float = 0.80,
    min_improvement: float = 0.0,
) -> dict:
    """Promote candidate model to production only when threshold and improvement gates pass."""
    cand_model = Path(candidate_model_path)
    cand_meta_file = Path(candidate_meta_path)
    prod_model = Path(prod_model_path)
    prod_meta_file = Path(prod_meta_path)

    if not cand_model.exists():
        raise FileNotFoundError(f"Candidate model not found: {cand_model}")
    if not cand_meta_file.exists():
        raise FileNotFoundError(f"Candidate metadata not found: {cand_meta_file}")

    candidate_meta = json.loads(cand_meta_file.read_text(encoding="utf-8"))
    candidate_accuracy = float(candidate_meta["accuracy"])

    previous_accuracy: Optional[float] = None
    if prod_meta_file.exists():
        prod_meta = json.loads(prod_meta_file.read_text(encoding="utf-8"))
        previous_accuracy = float(prod_meta["accuracy"])

    # Gate 1: Minimum absolute quality threshold
    if candidate_accuracy < min_accuracy:
        reason = (
            f"Candidate accuracy {candidate_accuracy:.4f} is below "
            f"minimum threshold {min_accuracy:.4f}."
        )
        result = {
            "promoted": False,
            "reason": reason,
            "candidate_accuracy": candidate_accuracy,
            "previous_accuracy": previous_accuracy,
        }
        print(f"REJECTED | {reason}")
        return result

    # Gate 2: Must strictly outperform existing production model (plus optional margin)
    if previous_accuracy is not None and candidate_accuracy <= previous_accuracy + min_improvement:
        reason = (
            f"Candidate accuracy {candidate_accuracy:.4f} does not beat "
            f"current production accuracy {previous_accuracy:.4f} "
            f"(required > {previous_accuracy + min_improvement:.4f})."
        )
        result = {
            "promoted": False,
            "reason": reason,
            "candidate_accuracy": candidate_accuracy,
            "previous_accuracy": previous_accuracy,
        }
        print(f"REJECTED | {reason}")
        return result

    # Atomic promotion to production paths
    prod_model.parent.mkdir(parents=True, exist_ok=True)
    tmp_model_path = prod_model.with_suffix(".joblib.tmp")
    shutil.copy2(cand_model, tmp_model_path)
    tmp_model_path.replace(prod_model)

    promoted_meta = {
        **candidate_meta,
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "previous_accuracy": previous_accuracy,
    }
    tmp_meta_path = prod_meta_file.with_suffix(".json.tmp")
    tmp_meta_path.write_text(json.dumps(promoted_meta, indent=2), encoding="utf-8")
    tmp_meta_path.replace(prod_meta_file)

    prev_str = f"{previous_accuracy:.4f}" if previous_accuracy is not None else "none"
    print(
        f"PROMOTED | candidate_accuracy={candidate_accuracy:.4f} "
        f"(previous={prev_str}, min_threshold={min_accuracy:.4f}) -> {prod_model}"
    )
    return {
        "promoted": True,
        "reason": "Candidate passed threshold and production comparison gates.",
        "candidate_accuracy": candidate_accuracy,
        "previous_accuracy": previous_accuracy,
        "prod_model_path": str(prod_model),
        "prod_meta_path": str(prod_meta_file),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and promote candidate ML model.")
    parser.add_argument("--candidate-model", type=str, default="models/candidate_model.joblib")
    parser.add_argument("--candidate-meta", type=str, default="models/candidate_meta.json")
    parser.add_argument("--prod-model", type=str, default="models/production_model.joblib")
    parser.add_argument("--prod-meta", type=str, default="models/prod_meta.json")
    parser.add_argument("--min-accuracy", type=float, default=0.80)
    parser.add_argument("--min-improvement", type=float, default=0.0)
    parser.add_argument(
        "--fail-on-reject",
        action="store_true",
        help="Exit with non-zero status code if the candidate model is rejected.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    outcome = evaluate_and_promote(
        candidate_model_path=args.candidate_model,
        candidate_meta_path=args.candidate_meta,
        prod_model_path=args.prod_model,
        prod_meta_path=args.prod_meta,
        min_accuracy=args.min_accuracy,
        min_improvement=args.min_improvement,
    )
    if args.fail_on_reject and not outcome["promoted"]:
        sys.exit(1)
