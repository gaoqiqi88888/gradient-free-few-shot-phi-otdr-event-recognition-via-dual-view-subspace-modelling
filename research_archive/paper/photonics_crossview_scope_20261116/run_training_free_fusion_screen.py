from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


ROOT = Path(r"C:\Users\rong")
PROJECT_DIR = ROOT / "paper" / "photonics_crossview_scope_20261116"
OUTPUT_DIR = PROJECT_DIR / "training_free_fusion_screen_20261118"
VIEWS = ["log_stft", "reshape64", "cwt"]
DEVELOPMENT_SEEDS = list(range(10))
CONFIRMATION_SEEDS = list(range(10, 20))
METHODS = [
    "arithmetic_mean",
    "stft_reshape_mean",
    "view_median",
    "borda_mean_rank",
    "robust_z_mean",
    "confidence_weighted_robust_z",
    "confidence_weighted_rank",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordinal_ranks(scores: np.ndarray) -> np.ndarray:
    # Distances are continuous; deterministic ordinal ranks are sufficient here.
    return np.argsort(np.argsort(scores, axis=-1), axis=-1).astype(np.float32)


def robust_z(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    median = np.median(scores, axis=-1, keepdims=True)
    mad = np.median(np.abs(scores - median), axis=-1, keepdims=True)
    scale = np.maximum(mad, 1e-6)
    return (scores - median) / scale, scale[..., 0]


def fuse(stacked: np.ndarray, method: str) -> np.ndarray:
    # stacked shape: views x seeds x shots x queries x classes
    if method == "arithmetic_mean":
        return stacked.mean(axis=0)
    if method == "stft_reshape_mean":
        return stacked[:2].mean(axis=0)
    if method == "view_median":
        return np.median(stacked, axis=0)

    ranks = ordinal_ranks(stacked)
    if method == "borda_mean_rank":
        return ranks.mean(axis=0)

    standardized, scales = robust_z(stacked)
    if method == "robust_z_mean":
        return standardized.mean(axis=0)

    sorted_scores = np.sort(stacked, axis=-1)
    raw_margin = sorted_scores[..., 1] - sorted_scores[..., 0]
    confidence = raw_margin / np.maximum(scales, 1e-6)
    confidence = np.maximum(confidence, 1e-6)
    weights = confidence / confidence.sum(axis=0, keepdims=True)
    if method == "confidence_weighted_robust_z":
        return (weights[..., None] * standardized).sum(axis=0)
    if method == "confidence_weighted_rank":
        return (weights[..., None] * ranks).sum(axis=0)
    raise ValueError(method)


def metrics(matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    prediction = matrix.argmin(axis=1)
    return {
        "accuracy": accuracy_score(labels, prediction),
        "balanced_accuracy": balanced_accuracy_score(labels, prediction),
        "macro_f1": f1_score(
            labels,
            prediction,
            labels=list(range(6)),
            average="macro",
            zero_division=0,
        ),
    }


def summarize(raw: pd.DataFrame, seeds: list[int], subset: str) -> pd.DataFrame:
    selected = raw[raw["seed"].isin(seeds)]
    summary = (
        selected.groupby(["method", "shot"])
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_sd=("macro_f1", "std"),
        )
        .reset_index()
    )
    summary.insert(0, "seed_subset", subset)
    return summary


def paired(raw: pd.DataFrame, seeds: list[int], subset: str) -> list[dict]:
    selected = raw[raw["seed"].isin(seeds)]
    baseline = selected[selected["method"] == "arithmetic_mean"][[
        "seed", "shot", "macro_f1"
    ]].rename(columns={"macro_f1": "baseline"})
    merged = selected.merge(baseline, on=["seed", "shot"], how="left")
    output = []
    for (method, shot), group in merged.groupby(["method", "shot"]):
        delta = (group["macro_f1"] - group["baseline"]).to_numpy()
        count = len(delta)
        standard_error = delta.std(ddof=1) / math.sqrt(count)
        critical = stats.t.ppf(0.975, df=count - 1)
        t_result = stats.ttest_1samp(delta, popmean=0.0)
        output.append(
            {
                "seed_subset": subset,
                "method": method,
                "shot": int(shot),
                "seed_count": count,
                "delta_macro_f1_mean": float(delta.mean()),
                "delta_macro_f1_sd": float(delta.std(ddof=1)),
                "delta_ci95_low": float(delta.mean() - critical * standard_error),
                "delta_ci95_high": float(delta.mean() + critical * standard_error),
                "paired_t_p_two_sided": float(t_result.pvalue),
                "improved_seeds": int((delta > 0).sum()),
                "tied_seeds": int(np.isclose(delta, 0).sum()),
                "degraded_seeds": int((delta < 0).sum()),
            }
        )
    return output


def main() -> None:
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    score_paths = {
        view: PROJECT_DIR / "scores" / f"validation_{view}_scores20.npz"
        for view in VIEWS
    }
    payload = {view: np.load(path) for view, path in score_paths.items()}
    reference = payload["log_stft"]
    query_indices = reference["query_indices"]
    query_labels = reference["query_labels"]
    seeds = reference["seeds"].astype(int).tolist()
    shots = reference["shots"].astype(int).tolist()
    for view in VIEWS[1:]:
        if not np.array_equal(payload[view]["query_indices"], query_indices):
            raise RuntimeError(f"query order mismatch: {view}")
        if not np.array_equal(payload[view]["seeds"], reference["seeds"]):
            raise RuntimeError(f"seed order mismatch: {view}")
        if not np.array_equal(payload[view]["shots"], reference["shots"]):
            raise RuntimeError(f"shot order mismatch: {view}")
    stacked = np.stack([payload[view]["scope_mean"] for view in VIEWS])

    protocol = {
        "purpose": "validation-only screen of parameter-free score-level fusion rules",
        "gradient_updates_on_otdr": 0,
        "test_split_used": False,
        "input_scores": {
            "source": "frozen SCOPE per-view class-distance matrices",
            "views": VIEWS,
            "query_split": "validation",
            "query_count": int(len(query_indices)),
            "support_seeds": seeds,
            "shots": shots,
            "files": {view: str(path) for view, path in score_paths.items()},
            "file_sha256": {view: sha256(path) for view, path in score_paths.items()},
        },
        "seed_partition": {
            "development": DEVELOPMENT_SEEDS,
            "confirmation": CONFIRMATION_SEEDS,
            "note": "The query split is shared; only support draws differ. This is not an independent dataset split.",
        },
        "methods": {
            "arithmetic_mean": "current equal-weight mean of three raw score matrices",
            "stft_reshape_mean": "fixed equal mean of log-STFT and reshape scores",
            "view_median": "elementwise median across the three raw score matrices",
            "borda_mean_rank": "within-query ordinal class ranks averaged across views",
            "robust_z_mean": "within-query median/MAD standardized scores averaged across views",
            "confidence_weighted_robust_z": "robust-z scores weighted by each view's best-vs-second class margin divided by MAD",
            "confidence_weighted_rank": "ordinal ranks weighted by the same normalized margin confidence",
        },
        "selection_rule": "A candidate must improve development and confirmation Macro-F1 without a systematic loss at K=4/8/16.",
        "limits": [
            "This is score-level post-processing; no support or query feature is changed.",
            "The candidate set is small and fixed in this protocol before result summarization.",
            "No test score file is opened.",
            "Paired t intervals are descriptive and unadjusted across exploratory methods.",
        ],
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = []
    for method in METHODS:
        fused = fuse(stacked, method)
        for seed_position, seed in enumerate(seeds):
            for shot_position, shot in enumerate(shots):
                rows.append(
                    {
                        "split": "validation",
                        "method": method,
                        "seed": seed,
                        "shot": shot,
                        **metrics(fused[seed_position, shot_position], query_labels),
                    }
                )
    raw = pd.DataFrame(rows)
    summaries = pd.concat(
        [
            summarize(raw, DEVELOPMENT_SEEDS, "development_0_9"),
            summarize(raw, CONFIRMATION_SEEDS, "confirmation_10_19"),
            summarize(raw, seeds, "all_20"),
        ],
        ignore_index=True,
    )
    comparisons = pd.DataFrame(
        paired(raw, DEVELOPMENT_SEEDS, "development_0_9")
        + paired(raw, CONFIRMATION_SEEDS, "confirmation_10_19")
        + paired(raw, seeds, "all_20")
    )
    raw.to_csv(OUTPUT_DIR / "raw.csv", index=False)
    summaries.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    comparisons.to_csv(OUTPUT_DIR / "paired_vs_arithmetic_mean.csv", index=False)
    receipt = {
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "query_count": int(len(query_indices)),
        "support_seed_count": len(seeds),
        "shots": shots,
        "methods": METHODS,
        "raw_rows": len(raw),
        "test_split_used": False,
        "artifacts": [
            "protocol.json",
            "raw.csv",
            "summary.csv",
            "paired_vs_arithmetic_mean.csv",
        ],
    }
    (OUTPUT_DIR / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
