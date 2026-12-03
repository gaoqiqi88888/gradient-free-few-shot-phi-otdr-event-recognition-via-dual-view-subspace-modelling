from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


ROOT = Path(r"C:\Users\rong")
SCREEN_DIR = ROOT / "paper" / "otdr_fewshot_screen_20261115"
PROJECT_DIR = ROOT / "paper" / "photonics_crossview_scope_20261116"
OUTPUT_DIR = PROJECT_DIR / "resolution_quick_screen_20261117"
DATA_DIR = ROOT / "方案二_组合2" / "data_and_results" / "norm_dataset_6class"
SOURCE_PROTOCOL = SCREEN_DIR / "protocol.json"
WEIGHT_PATH = ROOT / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"

sys.path.insert(0, str(SCREEN_DIR))
import run_screen as screen  # noqa: E402


REPRESENTATIONS = ["log_stft", "reshape64", "cwt"]
SEEDS = [0, 1, 2]
SHOTS = [1, 2, 4]
CLASS_COUNT = 6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def args_for_size(size: int, device: str) -> SimpleNamespace:
    if size <= 168:
        batch_size = 24
    elif size <= 224:
        batch_size = 16
    elif size <= 336:
        batch_size = 8
    else:
        batch_size = 4
    return SimpleNamespace(
        batch_size=batch_size,
        image_size=size,
        layers=[8, 9, 10, 11],
        pca_variance=0.99,
        pca_rank_cap=64,
        device=device,
    )


def select_fixed_indices(labels: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    source = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    support_orders = {
        seed: {
            class_id: source["selected"]["support_orders"][str(seed)][str(class_id)]
            for class_id in range(CLASS_COUNT)
        }
        for seed in SEEDS
    }
    support_indices = sorted(
        {
            index
            for seed in SEEDS
            for class_id in range(CLASS_COUNT)
            for index in support_orders[seed][class_id][: max(SHOTS)]
        }
    )
    source_queries = np.asarray(source["selected"]["query_indices"], dtype=np.int64)
    query_indices = np.concatenate(
        [source_queries[labels[source_queries] == class_id][:30] for class_id in range(CLASS_COUNT)]
    )
    return support_orders, np.asarray(support_indices, dtype=np.int64), query_indices


def load_or_extract(
    traces: np.ndarray,
    indices: np.ndarray,
    representation: str,
    size: int,
    model,
    device: torch.device,
) -> np.ndarray:
    feature_dir = OUTPUT_DIR / f"size_{size}" / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    feature_path = feature_dir / f"{representation}_mid_f16.npy"
    index_path = feature_dir / "indices.npy"
    if feature_path.exists() and index_path.exists() and np.array_equal(np.load(index_path), indices):
        return np.load(feature_path, mmap_mode="r")
    mid, _ = screen.extract_features(
        traces,
        indices,
        representation,
        model,
        args_for_size(size, str(device)),
        device,
    )
    np.save(index_path, indices)
    np.save(feature_path, mid.astype(np.float16))
    return np.load(feature_path, mmap_mode="r")


@torch.inference_mode()
def score_representation(
    features: np.ndarray,
    feature_indices: np.ndarray,
    query_indices: np.ndarray,
    support_orders: dict,
    device: torch.device,
) -> tuple[dict, dict]:
    index_to_row = {int(index): row for row, index in enumerate(feature_indices)}
    query_rows = [index_to_row[int(index)] for index in query_indices]
    query = torch.from_numpy(np.asarray(features[query_rows], dtype=np.float32)).to(device)
    query_flat = query.reshape(-1, query.shape[-1])
    n_query, n_tokens = query.shape[:2]
    scope_matrices: dict[tuple[int, int], np.ndarray] = {}
    subspace_matrices: dict[tuple[int, int], np.ndarray] = {}

    for seed in SEEDS:
        for shot in SHOTS:
            scope_matrix = np.zeros((n_query, CLASS_COUNT), dtype=np.float32)
            subspace_matrix = np.zeros((n_query, CLASS_COUNT), dtype=np.float32)
            for class_id in range(CLASS_COUNT):
                torch.manual_seed(900000 + seed * 100 + shot * 10 + class_id)
                support_ids = support_orders[seed][class_id][:shot]
                support_rows = [index_to_row[int(index)] for index in support_ids]
                support = torch.from_numpy(
                    np.asarray(features[support_rows], dtype=np.float32)
                ).to(device).reshape(-1, features.shape[-1])
                pca_model = screen.fit_pca(support, 0.99, 64)
                token_scores = screen.token_scores(query_flat, support, pca_model, chunk=4096)
                scope = token_scores["scope_max"].reshape(n_query, n_tokens).mean(dim=1)
                top_count = max(1, math.ceil(n_tokens * 0.01))
                subspace = token_scores["subspace_pca"].reshape(n_query, n_tokens).topk(
                    top_count, dim=1
                ).values.mean(dim=1)
                scope_matrix[:, class_id] = scope.cpu().numpy()
                subspace_matrix[:, class_id] = subspace.cpu().numpy()
            scope_matrices[(seed, shot)] = scope_matrix
            subspace_matrices[(seed, shot)] = subspace_matrix
            print(f"[score] seed={seed} K={shot} tokens={n_tokens}", flush=True)
    return scope_matrices, subspace_matrices


def metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    prediction = scores.argmin(axis=1)
    return {
        "accuracy": accuracy_score(labels, prediction),
        "balanced_accuracy": balanced_accuracy_score(labels, prediction),
        "macro_f1": f1_score(
            labels,
            prediction,
            labels=list(range(CLASS_COUNT)),
            average="macro",
            zero_division=0,
        ),
    }


def run_size(
    size: int,
    traces: np.ndarray,
    labels: np.ndarray,
    feature_indices: np.ndarray,
    query_indices: np.ndarray,
    support_orders: dict,
    model,
    device: torch.device,
) -> list[dict]:
    scope_by_view = {}
    subspace_reshape = None
    for representation in REPRESENTATIONS:
        print(f"[size={size}] extracting {representation}", flush=True)
        features = load_or_extract(
            traces, feature_indices, representation, size, model, device
        )
        scope, subspace = score_representation(
            features, feature_indices, query_indices, support_orders, device
        )
        scope_by_view[representation] = scope
        if representation == "reshape64":
            subspace_reshape = subspace

    query_labels = labels[query_indices]
    rows = []
    for seed in SEEDS:
        for shot in SHOTS:
            key = (seed, shot)
            methods = {
                "SubspaceAD-style": subspace_reshape[key],
                "SCOPE-log-STFT": scope_by_view["log_stft"][key],
                "SCOPE-reshape": scope_by_view["reshape64"][key],
                "SCOPE-CWT": scope_by_view["cwt"][key],
                "SCOPE-STFT+reshape": 0.5
                * (scope_by_view["log_stft"][key] + scope_by_view["reshape64"][key]),
                "CrossView-SCOPE": (
                    scope_by_view["log_stft"][key]
                    + scope_by_view["reshape64"][key]
                    + scope_by_view["cwt"][key]
                )
                / 3.0,
            }
            for method, matrix in methods.items():
                rows.append(
                    {
                        "image_size": size,
                        "token_grid": size // 14,
                        "tokens": (size // 14) ** 2,
                        "method": method,
                        "seed": seed,
                        "shot": shot,
                        **metrics(matrix, query_labels),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[168, 224, 336])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    traces = np.load(DATA_DIR / "traces.npy", mmap_mode="r")
    labels = np.load(DATA_DIR / "labels.npy")
    support_orders, support_indices, query_indices = select_fixed_indices(labels)
    feature_indices = np.concatenate([support_indices, query_indices])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = screen.load_backbone(device)

    protocol = {
        "purpose": "rapid controlled input-resolution screen; not a final manuscript experiment",
        "sizes": args.sizes,
        "representations": REPRESENTATIONS,
        "shots": SHOTS,
        "seeds": SEEDS,
        "query_source": "fixed validation subset only",
        "query_per_class": 30,
        "query_indices": query_indices.tolist(),
        "support_orders": support_orders,
        "test_split_used": False,
        "backbone": "frozen DINOv2-S/14",
        "weights_sha256": sha256(WEIGHT_PATH),
        "layers_zero_based": [8, 9, 10, 11],
        "pca_variance": 0.99,
        "pca_rank_cap": 64,
        "pca_randomization": "torch.manual_seed(900000 + seed*100 + K*10 + class_id) before each fit",
        "limits": [
            "This screen changes input resolution and token count together.",
            "The balanced validation subset is for mechanism diagnosis only.",
            "The screen does not test aspect-preserving rectangular inputs.",
        ],
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    all_rows = []
    for size in args.sizes:
        all_rows.extend(
            run_size(
                size,
                traces,
                labels,
                feature_indices,
                query_indices,
                support_orders,
                model,
                device,
            )
        )
        pd.DataFrame(all_rows).to_csv(OUTPUT_DIR / "raw.csv", index=False)

    raw = pd.DataFrame(all_rows)
    summary = (
        raw.groupby(["image_size", "token_grid", "tokens", "method", "shot"])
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
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    receipt = {
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "raw_rows": len(raw),
        "summary_rows": len(summary),
        "device": str(device),
        "artifacts": ["protocol.json", "raw.csv", "summary.csv"],
    }
    (OUTPUT_DIR / "receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
