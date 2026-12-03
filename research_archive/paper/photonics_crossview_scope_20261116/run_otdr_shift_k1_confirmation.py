from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)


ROOT = Path(r"C:\Users\rong")
PROJECT_DIR = ROOT / "paper" / "photonics_crossview_scope_20261116"
FORMAL_DIR = ROOT / "paper" / "otdr_fewshot_formal_20261115"
OUTPUT_DIR = PROJECT_DIR / "otdr_shift_k1_confirmation_20261118"
QUICK_DIR = PROJECT_DIR / "otdr_support_stability_quick_screen_20261118"

sys.path.insert(0, str(PROJECT_DIR))
import run_otdr_support_stability_quick_screen as quick  # noqa: E402


VIEWS = ["log_stft", "reshape64"]
SEEDS = list(range(20))
SHOT = 1
SHIFT_VALUES = quick.SHIFT_VALUES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.inference_mode()
def extract_shift_features(
    traces: np.ndarray,
    support_indices: np.ndarray,
    representation: str,
    model,
    device: torch.device,
) -> np.ndarray:
    feature_dir = OUTPUT_DIR / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    index_path = feature_dir / "support_indices.npy"
    feature_path = feature_dir / f"{representation}_otdr_shift8_f16.npy"
    if feature_path.exists() and index_path.exists() and np.array_equal(
        np.load(index_path), support_indices
    ):
        return np.load(feature_path, mmap_mode="r")

    np.save(index_path, support_indices)
    output = []
    amp = device.type == "cuda"
    for start in range(0, len(support_indices), 8):
        batch_indices = support_indices[start:start + 8]
        variants = []
        for index in batch_indices:
            trace = np.asarray(traces[int(index)], dtype=np.float32)
            variants.append(trace.copy())
            variants.extend(quick.shift_non_circular(trace, shift) for shift in SHIFT_VALUES)
        images = quick.previous.screen.make_images(
            np.stack(variants), representation, quick.IMAGE_SIZE, device
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            layers = model.get_intermediate_layers(images, n=[8, 9, 10, 11])
            features = F.normalize(torch.stack(layers).mean(dim=0).float(), dim=-1)
        features = features.reshape(
            len(batch_indices), 1 + len(SHIFT_VALUES), features.shape[1], features.shape[2]
        )
        output.append(features.cpu().half().numpy())
        print(
            f"[extract-confirm] {representation}: "
            f"{min(start + 8, len(support_indices))}/{len(support_indices)}",
            flush=True,
        )
    result = np.concatenate(output, axis=0)
    np.save(feature_path, result)
    return np.load(feature_path, mmap_mode="r")


@torch.inference_mode()
def score_view(
    query: torch.Tensor,
    augmented_support: np.ndarray,
    support_indices: np.ndarray,
    support_orders: dict[int, dict[int, list[int]]],
    view_position: int,
    device: torch.device,
) -> np.ndarray:
    support_row = {int(index): row for row, index in enumerate(support_indices)}
    query_flat = query.reshape(-1, query.shape[-1])
    n_query, n_tokens = query.shape[:2]
    matrices = np.zeros((len(SEEDS), n_query, 6), dtype=np.float32)
    top_count = max(1, math.ceil(n_tokens * 0.10))
    for seed_position, seed in enumerate(SEEDS):
        for class_id in range(6):
            index = support_orders[seed][class_id][0]
            support = torch.from_numpy(
                np.asarray(augmented_support[support_row[int(index)]], dtype=np.float32)
            ).to(device).reshape(-1, augmented_support.shape[-1])
            torch.manual_seed(900000 + seed * 100 + SHOT * 10 + class_id)
            pca_model = quick.previous.screen.fit_pca(
                support,
                quick.previous.PCA_VARIANCE,
                quick.previous.PCA_RANK_CAP,
            )
            values = score_tokens_large(query_flat, support, pca_model).reshape(n_query, n_tokens)
            matrices[seed_position, :, class_id] = (
                values.topk(top_count, dim=1).values.mean(dim=1).cpu().numpy()
            )
        print(f"[confirm-score] view={view_position} seed={seed} K=1", flush=True)
    return matrices


def score_tokens_large(
    query: torch.Tensor,
    support: torch.Tensor,
    pca_model,
) -> torch.Tensor:
    mean, basis, pca_scale = pca_model
    memory_scale = quick.previous.screen.internal_memory_scale(support)
    parts = []
    for start in range(0, query.shape[0], 8192):
        q = query[start:start + 8192]
        centered = q - mean
        residual2 = centered.square().sum(dim=1)
        if basis.shape[1]:
            residual2 = residual2 - (centered @ basis).square().sum(dim=1)
        pca = residual2.clamp_min(0).sqrt() / pca_scale
        nearest_similarity = (q @ support.T).max(dim=1).values
        memory = (2.0 - 2.0 * nearest_similarity).clamp_min(0).sqrt() / memory_scale
        parts.append(torch.maximum(pca, memory))
    return torch.cat(parts)


def metrics(matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    prediction = matrix.argmin(axis=1)
    return {
        "accuracy": accuracy_score(labels, prediction),
        "balanced_accuracy": balanced_accuracy_score(labels, prediction),
        "macro_f1": f1_score(
            labels, prediction, labels=list(range(6)), average="macro", zero_division=0
        ),
    }


def comparison(raw: pd.DataFrame, seeds: list[int], label: str) -> dict:
    subset = raw[raw["seed"].isin(seeds)]
    pivot = subset.pivot(index="seed", columns="method", values="macro_f1")
    delta = (
        pivot["OTDR-shift8-STFT+reshape-TVaR10"]
        - pivot["CrossView-SCOPE-current"]
    ).to_numpy()
    count = len(delta)
    standard_error = delta.std(ddof=1) / math.sqrt(count)
    critical = stats.t.ppf(0.975, df=count - 1)
    t_result = stats.ttest_1samp(delta, popmean=0.0)
    return {
        "subset": label,
        "seed_count": count,
        "seeds": seeds,
        "baseline_macro_f1_mean": float(pivot["CrossView-SCOPE-current"].mean()),
        "candidate_macro_f1_mean": float(pivot["OTDR-shift8-STFT+reshape-TVaR10"].mean()),
        "paired_delta_mean": float(delta.mean()),
        "paired_delta_sd": float(delta.std(ddof=1)),
        "paired_delta_ci95_low": float(delta.mean() - critical * standard_error),
        "paired_delta_ci95_high": float(delta.mean() + critical * standard_error),
        "paired_t_p_two_sided": float(t_result.pvalue),
        "improved_seeds": int((delta > 0).sum()),
        "tied_seeds": int(np.isclose(delta, 0).sum()),
        "degraded_seeds": int((delta < 0).sum()),
    }


def main() -> None:
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    project_protocol = json.loads((PROJECT_DIR / "protocol.json").read_text(encoding="utf-8"))
    quick_protocol = json.loads((QUICK_DIR / "protocol.json").read_text(encoding="utf-8"))
    support_orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in project_protocol["formal"]["support_orders"].items()
    }
    support_indices = np.asarray(
        sorted(
            {
                support_orders[seed][class_id][0]
                for seed in SEEDS
                for class_id in range(6)
            }
        ),
        dtype=np.int64,
    )
    traces_path = Path(project_protocol["data"]["traces"])
    labels_path = Path(project_protocol["data"]["labels"])
    split_path = Path(project_protocol["data"]["split"])
    traces = np.load(traces_path, mmap_mode="r")
    labels = np.load(labels_path)
    splits = np.load(split_path)
    query_indices = splits["validation"].astype(np.int64)
    query_labels = labels[query_indices]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = quick.previous.screen.load_backbone(device)

    candidate_by_view = {}
    for view_position, view in enumerate(VIEWS):
        augmented = extract_shift_features(
            traces, support_indices, view, model, device
        )
        source_indices = np.load(FORMAL_DIR / "features" / f"{view}_indices.npy")
        source_features = np.load(
            FORMAL_DIR / "features" / f"{view}_mid_f16.npy", mmap_mode="r"
        )
        source_row = {int(index): row for row, index in enumerate(source_indices)}
        query_rows = [source_row[int(index)] for index in query_indices]
        query = torch.from_numpy(
            np.asarray(source_features[query_rows], dtype=np.float32)
        ).to(device)
        candidate_by_view[view] = score_view(
            query,
            augmented,
            support_indices,
            support_orders,
            view_position,
            device,
        )
        del query
        torch.cuda.empty_cache()

    candidate = 0.5 * (
        candidate_by_view["log_stft"] + candidate_by_view["reshape64"]
    )
    existing = {
        view: np.load(PROJECT_DIR / "scores" / f"validation_{view}_scores20.npz")
        for view in ["log_stft", "reshape64", "cwt"]
    }
    for view, payload in existing.items():
        if not np.array_equal(payload["query_indices"], query_indices):
            raise RuntimeError(f"validation query order changed for {view}")
        if not np.array_equal(payload["seeds"], np.asarray(SEEDS)):
            raise RuntimeError(f"support seed order changed for {view}")
    shot_position = int(np.flatnonzero(existing["log_stft"]["shots"] == SHOT)[0])
    baseline = np.mean(
        np.stack(
            [existing[view]["scope_mean"][:, shot_position] for view in existing]
        ),
        axis=0,
    )

    rows = []
    per_class_rows = []
    for seed_position, seed in enumerate(SEEDS):
        for method, matrix in [
            ("CrossView-SCOPE-current", baseline[seed_position]),
            ("OTDR-shift8-STFT+reshape-TVaR10", candidate[seed_position]),
        ]:
            prediction = matrix.argmin(axis=1)
            rows.append(
                {
                    "split": "validation",
                    "method": method,
                    "seed": seed,
                    "shot": SHOT,
                    **metrics(matrix, query_labels),
                }
            )
            precision, recall, f1, support = precision_recall_fscore_support(
                query_labels,
                prediction,
                labels=list(range(6)),
                zero_division=0,
            )
            for class_id, class_name in enumerate(project_protocol["data"]["class_names"]):
                per_class_rows.append(
                    {
                        "split": "validation",
                        "method": method,
                        "seed": seed,
                        "shot": SHOT,
                        "class_id": class_id,
                        "class_name": class_name,
                        "support": int(support[class_id]),
                        "precision": precision[class_id],
                        "recall": recall[class_id],
                        "f1": f1[class_id],
                    }
                )
    raw = pd.DataFrame(rows)
    per_class = pd.DataFrame(per_class_rows)
    summary = (
        raw.groupby(["split", "method", "shot"])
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
    comparisons = [
        comparison(raw, SEEDS, "all_20_support_seeds"),
        comparison(raw, list(range(3, 20)), "confirmation_seeds_3_to_19"),
        comparison(raw, [0, 1, 2], "screening_seeds_0_to_2"),
    ]

    protocol = {
        "purpose": "validation-only confirmation of the K=1 candidate selected in the rapid screen",
        "selection_source": str(QUICK_DIR / "summary.csv"),
        "candidate": {
            "shots": 1,
            "views": VIEWS,
            "support_augmentation": "original plus non-circular shifts of +/-16, +/-32, +/-64, +/-128 samples",
            "token_aggregation": "top-tail mean over the largest 10% of SCOPE token distances",
            "view_fusion": "unweighted arithmetic mean",
            "gradient_updates_on_otdr": 0,
        },
        "evaluation": {
            "query_split": "validation only",
            "query_count": int(len(query_indices)),
            "query_indices_sha256": hashlib.sha256(query_indices.tobytes()).hexdigest(),
            "support_seed_count": len(SEEDS),
            "support_indices": support_indices.tolist(),
            "screening_seeds": [0, 1, 2],
            "confirmation_seeds": list(range(3, 20)),
            "test_split_used": False,
        },
        "provenance": {
            "quick_protocol_sha256": sha256(QUICK_DIR / "protocol.json"),
            "formal_protocol_sha256": sha256(PROJECT_DIR / "protocol.json"),
            "weights_sha256": sha256(quick.previous.WEIGHT_PATH),
        },
        "limits": [
            "Seeds 3-19 were not used in the three-seed quick screen, but the validation query split is shared.",
            "The candidate is K=1-specific and is not a unified replacement for the current method.",
            "Only one preselected candidate is compared with the current method in this confirmation run.",
            "No test query is evaluated.",
        ],
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    raw.to_csv(OUTPUT_DIR / "raw.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    per_class.to_csv(OUTPUT_DIR / "per_class_raw.csv", index=False)
    per_class.groupby(["split", "method", "shot", "class_id", "class_name", "support"]).agg(
        precision_mean=("precision", "mean"),
        precision_sd=("precision", "std"),
        recall_mean=("recall", "mean"),
        recall_sd=("recall", "std"),
        f1_mean=("f1", "mean"),
        f1_sd=("f1", "std"),
    ).reset_index().to_csv(OUTPUT_DIR / "per_class_summary.csv", index=False)
    (OUTPUT_DIR / "paired_comparison.json").write_text(
        json.dumps(comparisons, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    receipt = {
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "device": str(device),
        "query_count": int(len(query_indices)),
        "support_seed_count": len(SEEDS),
        "test_split_used": False,
        "artifacts": [
            "protocol.json",
            "raw.csv",
            "summary.csv",
            "paired_comparison.json",
            "per_class_raw.csv",
            "per_class_summary.csv",
        ],
    }
    (OUTPUT_DIR / "receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
