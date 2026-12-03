from __future__ import annotations

import hashlib
import json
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
FORMAL_DIR = ROOT / "paper" / "otdr_fewshot_formal_20261115"
PROJECT_DIR = ROOT / "paper" / "photonics_crossview_scope_20261116"
OUTPUT_DIR = PROJECT_DIR / "k32_quick_screen_20261118"
SOURCE_PROTOCOL = SCREEN_DIR / "protocol.json"
PROJECT_PROTOCOL = PROJECT_DIR / "protocol.json"
WEIGHT_PATH = ROOT / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"

sys.path.insert(0, str(SCREEN_DIR))
import run_screen as screen  # noqa: E402


VIEWS = ["log_stft", "reshape64", "cwt"]
SEEDS = [0, 1, 2]
SHOTS = [8, 16, 32]
CLASS_COUNT = 6
QUERY_PER_CLASS = 30


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def screen_args(device: str) -> SimpleNamespace:
    return SimpleNamespace(
        batch_size=24,
        image_size=168,
        layers=[8, 9, 10, 11],
        pca_variance=0.99,
        pca_rank_cap=64,
        device=device,
    )


def select_indices(
    labels: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    formal_orders: dict,
) -> tuple[dict, np.ndarray, np.ndarray]:
    orders = {}
    support_union = set()
    for seed in SEEDS:
        rng = np.random.default_rng(41000 + seed)
        orders[seed] = {}
        for class_id in range(CLASS_COUNT):
            candidates = train_indices[labels[train_indices] == class_id].copy()
            rng.shuffle(candidates)
            chosen = candidates[: max(SHOTS)].astype(int).tolist()
            expected = formal_orders[str(seed)][str(class_id)]
            if chosen[:16] != expected[:16]:
                raise RuntimeError(
                    f"support sequence changed for seed={seed}, class={class_id}"
                )
            orders[seed][class_id] = chosen
            support_union.update(chosen)

    source = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    source_queries = np.asarray(source["selected"]["query_indices"], dtype=np.int64)
    query_indices = np.concatenate(
        [
            source_queries[labels[source_queries] == class_id][:QUERY_PER_CLASS]
            for class_id in range(CLASS_COUNT)
        ]
    )
    if not set(query_indices.tolist()) <= set(validation_indices.tolist()):
        raise RuntimeError("query subset is not contained in validation split")
    return orders, np.asarray(sorted(support_union), dtype=np.int64), query_indices


def load_features(
    traces: np.ndarray,
    required_indices: np.ndarray,
    view: str,
    model,
    device: torch.device,
) -> np.ndarray:
    source_indices = np.load(FORMAL_DIR / "features" / f"{view}_indices.npy")
    source_features = np.load(
        FORMAL_DIR / "features" / f"{view}_mid_f16.npy", mmap_mode="r"
    )
    source_row = {int(index): row for row, index in enumerate(source_indices)}
    missing = np.asarray(
        [int(index) for index in required_indices if int(index) not in source_row],
        dtype=np.int64,
    )
    cache_dir = OUTPUT_DIR / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing_index_path = cache_dir / "missing_indices.npy"
    missing_feature_path = cache_dir / f"{view}_missing_mid_f16.npy"
    if missing.size:
        reuse = (
            missing_index_path.exists()
            and missing_feature_path.exists()
            and np.array_equal(np.load(missing_index_path), missing)
        )
        if reuse:
            missing_features = np.load(missing_feature_path, mmap_mode="r")
        else:
            extracted, _ = screen.extract_features(
                traces,
                missing,
                view,
                model,
                screen_args(str(device)),
                device,
            )
            np.save(missing_index_path, missing)
            np.save(missing_feature_path, extracted.astype(np.float16))
            missing_features = np.load(missing_feature_path, mmap_mode="r")
        missing_row = {int(index): row for row, index in enumerate(missing)}
    else:
        missing_features = None
        missing_row = {}

    rows = []
    for index in required_indices:
        index = int(index)
        if index in source_row:
            rows.append(np.asarray(source_features[source_row[index]], dtype=np.float16))
        else:
            rows.append(np.asarray(missing_features[missing_row[index]], dtype=np.float16))
    return np.stack(rows)


@torch.inference_mode()
def score_view(
    features: np.ndarray,
    required_indices: np.ndarray,
    query_indices: np.ndarray,
    support_orders: dict,
    view_position: int,
    device: torch.device,
) -> dict[tuple[int, int], np.ndarray]:
    row_map = {int(index): row for row, index in enumerate(required_indices)}
    query_rows = [row_map[int(index)] for index in query_indices]
    query = torch.from_numpy(
        np.asarray(features[query_rows], dtype=np.float32)
    ).to(device)
    query_flat = query.reshape(-1, query.shape[-1])
    n_query, n_tokens = query.shape[:2]
    matrices = {}
    for seed in SEEDS:
        for shot in SHOTS:
            matrix = np.zeros((n_query, CLASS_COUNT), dtype=np.float32)
            for class_id in range(CLASS_COUNT):
                support_ids = support_orders[seed][class_id][:shot]
                support_rows = [row_map[int(index)] for index in support_ids]
                support = torch.from_numpy(
                    np.asarray(features[support_rows], dtype=np.float32)
                ).to(device).reshape(-1, features.shape[-1])
                torch.manual_seed(
                    932000 + view_position * 10000 + seed * 100 + shot * 10 + class_id
                )
                pca_model = screen.fit_pca(support, 0.99, 64)
                values = screen.token_scores(
                    query_flat, support, pca_model, chunk=4096
                )["scope_max"].reshape(n_query, n_tokens)
                matrix[:, class_id] = values.mean(dim=1).cpu().numpy()
            matrices[(seed, shot)] = matrix
            print(f"[score-k32] view={view_position} seed={seed} K={shot}", flush=True)
    return matrices


def metrics(matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    prediction = matrix.argmin(axis=1)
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


def main() -> None:
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    project = json.loads(PROJECT_PROTOCOL.read_text(encoding="utf-8"))
    traces_path = Path(project["data"]["traces"])
    labels_path = Path(project["data"]["labels"])
    split_path = Path(project["data"]["split"])
    traces = np.load(traces_path, mmap_mode="r")
    labels = np.load(labels_path)
    splits = np.load(split_path)
    support_orders, support_indices, query_indices = select_indices(
        labels,
        splits["train"],
        splits["validation"],
        project["formal"]["support_orders"],
    )
    required_indices = np.concatenate([support_indices, query_indices])
    query_labels = labels[query_indices]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = screen.load_backbone(device)

    protocol = {
        "purpose": (
            f"rapid paired K={min(SHOTS)}-{max(SHOTS)} saturation screen; "
            "not a final manuscript experiment"
        ),
        "gradient_updates_on_otdr": 0,
        "test_split_used": False,
        "data": {
            "support_source": "fixed training split",
            "query_source": "fixed balanced validation subset",
            "support_seeds": SEEDS,
            "shots": SHOTS,
            "query_per_class": QUERY_PER_CLASS,
            "query_count": int(len(query_indices)),
            "support_union_count": int(len(support_indices)),
            "support_orders": support_orders,
            "query_indices": query_indices.tolist(),
        },
        "method": {
            "backbone": "frozen DINOv2-S/14",
            "weights_sha256": sha256(WEIGHT_PATH),
            "views": VIEWS,
            "image_size": 168,
            "layers_zero_based": [8, 9, 10, 11],
            "pca_variance": 0.99,
            "pca_rank_cap": 64,
            "token_aggregation": "mean",
            "view_fusion": "unweighted arithmetic mean",
        },
        "limits": [
            "Only three support seeds and 30 validation queries per class are used.",
            f"K={max(SHOTS)} is a saturation diagnostic, not the primary few-shot setting.",
            "The first 16 support items per seed and class are verified against the formal protocol.",
            "No test query is selected or scored.",
        ],
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    scores_by_view = {}
    for view_position, view in enumerate(VIEWS):
        print(f"[feature-k32] {view}", flush=True)
        features = load_features(
            traces, required_indices, view, model, device
        )
        scores_by_view[view] = score_view(
            features,
            required_indices,
            query_indices,
            support_orders,
            view_position,
            device,
        )

    rows = []
    for seed in SEEDS:
        for shot in SHOTS:
            key = (seed, shot)
            matrices = {
                "SCOPE-log-STFT": scores_by_view["log_stft"][key],
                "SCOPE-reshape": scores_by_view["reshape64"][key],
                "SCOPE-CWT": scores_by_view["cwt"][key],
            }
            matrices["SCOPE-STFT+reshape"] = 0.5 * (
                matrices["SCOPE-log-STFT"] + matrices["SCOPE-reshape"]
            )
            matrices["CrossView-SCOPE"] = (
                matrices["SCOPE-log-STFT"]
                + matrices["SCOPE-reshape"]
                + matrices["SCOPE-CWT"]
            ) / 3.0
            for method, matrix in matrices.items():
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "shot": shot,
                        **metrics(matrix, query_labels),
                    }
                )
    raw = pd.DataFrame(rows)
    summary = (
        raw.groupby(["method", "shot"])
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
    raw.to_csv(OUTPUT_DIR / "raw.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    receipt = {
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "device": str(device),
        "raw_rows": len(raw),
        "summary_rows": len(summary),
        "test_split_used": False,
        "artifacts": ["protocol.json", "raw.csv", "summary.csv"],
    }
    (OUTPUT_DIR / "receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
