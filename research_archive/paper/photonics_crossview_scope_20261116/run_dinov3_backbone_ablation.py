from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


ROOT = Path(r"C:\Users\rong")
PROJECT = ROOT / "paper" / "photonics_crossview_scope_20261116"
SOURCE = ROOT / "paper" / "otdr_fewshot_formal_20261115"
SCREEN = ROOT / "paper" / "otdr_fewshot_screen_20261115"
OUT = PROJECT / "backbone_ablation_dinov3_20261116"
FEATURES = OUT / "features"
SCORES = OUT / "scores"
VIEWS = ["log_stft", "reshape64", "cwt"]
SEEDS = list(range(5))
SHOT = 16
MODEL_NAME = "vit_small_patch16_dinov3.lvd1689m"
IMAGE_SIZE = 192
LAYERS = [8, 9, 10, 11]

sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SCREEN))
import formal_common as common  # noqa: E402
import run_screen as screen  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_backbone(device: torch.device):
    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
        img_size=IMAGE_SIZE,
    )
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@torch.inference_mode()
def extract_features(
    traces: np.ndarray,
    indices: np.ndarray,
    representation: str,
    model,
    device: torch.device,
    batch_size: int = 24,
) -> np.ndarray:
    parts = []
    args = SimpleNamespace(batch_size=batch_size, image_size=IMAGE_SIZE)
    amp = device.type == "cuda"
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        images = screen.make_images(
            traces[batch_indices], representation, args.image_size, device
        )
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp
        ):
            layers = model.forward_intermediates(
                images,
                indices=LAYERS,
                norm=True,
                output_fmt="NLC",
                intermediates_only=True,
            )
            tokens = torch.stack(layers).mean(dim=0)
            tokens = F.normalize(tokens.float(), dim=-1)
        parts.append(tokens.cpu().half().numpy())
        done = min(start + batch_size, len(indices))
        print(f"[{representation}] features {done}/{len(indices)}", flush=True)
    return np.concatenate(parts)


def cached_features(
    traces: np.ndarray,
    indices: np.ndarray,
    representation: str,
    model,
    device: torch.device,
) -> np.ndarray:
    FEATURES.mkdir(parents=True, exist_ok=True)
    index_path = FEATURES / "indices.npy"
    feature_path = FEATURES / f"{representation}_mid_f16.npy"
    if index_path.exists() and feature_path.exists():
        cached_indices = np.load(index_path)
        if np.array_equal(cached_indices, indices):
            print(f"Reusing {feature_path}", flush=True)
            return np.load(feature_path, mmap_mode="r")
    values = extract_features(traces, indices, representation, model, device)
    np.save(index_path, indices)
    np.save(feature_path, values)
    return values


def evaluate_closed(matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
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


def evaluate_open(
    class_matrix: np.ndarray, rejection: np.ndarray, labels: np.ndarray
) -> list[dict[str, float | str]]:
    rows = []
    for unknown in range(5):
        known = [value for value in range(6) if value != unknown]
        prediction = np.asarray(known)[np.argmin(class_matrix[:, known], axis=1)]
        score = np.min(rejection[:, known], axis=1)
        unknown_mask = labels == unknown
        known_mask = ~unknown_mask
        binary = unknown_mask.astype(int)
        rows.append(
            {
                "unknown_class": common.CLASS_NAMES[unknown],
                "auroc": roc_auc_score(binary, score),
                "aupr": average_precision_score(binary, score),
                "fpr95": screen.fpr_at_95_tpr(binary, score),
                "oscr": screen.oscr_score(
                    labels[known_mask],
                    prediction[known_mask],
                    score[known_mask],
                    score[unknown_mask],
                ),
                "known_macro_f1": f1_score(
                    labels[known_mask],
                    prediction[known_mask],
                    labels=known,
                    average="macro",
                    zero_division=0,
                ),
            }
        )
    return rows


def summarize_dinov3(
    payloads: dict[str, dict[str, np.ndarray]], labels: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    closed_rows = []
    open_rows = []
    fused = np.mean(
        np.stack([payloads[view]["scope_mean"] for view in VIEWS]), axis=0
    )
    rejection = payloads["reshape64"]["memory_mean"]
    for seed_position, seed in enumerate(SEEDS):
        matrix = fused[seed_position]
        closed_rows.append(
            {"backbone": "DINOv3-S/16", "seed": seed, **evaluate_closed(matrix, labels)}
        )
        for row in evaluate_open(matrix, rejection[seed_position], labels):
            open_rows.append({"backbone": "DINOv3-S/16", "seed": seed, **row})
    return pd.DataFrame(closed_rows), pd.DataFrame(open_rows)


def load_dinov2_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    payloads = {
        view: np.load(PROJECT / "scores" / f"test_{view}_scores20.npz")
        for view in VIEWS
    }
    labels = payloads["reshape64"]["query_labels"]
    shot_position = int(np.flatnonzero(payloads["reshape64"]["shots"] == SHOT)[0])
    fused = np.mean(
        np.stack(
            [payloads[view]["scope_mean"][:5, shot_position] for view in VIEWS]
        ),
        axis=0,
    )
    rejection = payloads["reshape64"]["memory_mean"][:5, shot_position]
    closed_rows = []
    open_rows = []
    for seed_position, seed in enumerate(SEEDS):
        matrix = fused[seed_position]
        closed_rows.append(
            {"backbone": "DINOv2-S/14", "seed": seed, **evaluate_closed(matrix, labels)}
        )
        for row in evaluate_open(matrix, rejection[seed_position], labels):
            open_rows.append({"backbone": "DINOv2-S/14", "seed": seed, **row})
    return pd.DataFrame(closed_rows), pd.DataFrame(open_rows)


def paired_interval(differences: np.ndarray) -> tuple[float, float]:
    from scipy.stats import t

    mean = float(np.mean(differences))
    if len(differences) < 2:
        return mean, mean
    half = float(
        t.ppf(0.975, len(differences) - 1)
        * np.std(differences, ddof=1)
        / math.sqrt(len(differences))
    )
    return mean - half, mean + half


def write_summaries(closed: pd.DataFrame, opened: pd.DataFrame) -> None:
    closed.to_csv(OUT / "backbone_closed_raw.csv", index=False)
    opened.to_csv(OUT / "backbone_open_raw.csv", index=False)
    closed_summary = (
        closed.groupby("backbone")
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
    open_seed = (
        opened.groupby(["backbone", "seed"])
        .agg(
            auroc=("auroc", "mean"),
            aupr=("aupr", "mean"),
            fpr95=("fpr95", "mean"),
            oscr=("oscr", "mean"),
            known_macro_f1=("known_macro_f1", "mean"),
        )
        .reset_index()
    )
    open_summary = (
        open_seed.groupby("backbone")
        .agg(
            auroc_mean=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            aupr_mean=("aupr", "mean"),
            aupr_sd=("aupr", "std"),
            fpr95_mean=("fpr95", "mean"),
            fpr95_sd=("fpr95", "std"),
            oscr_mean=("oscr", "mean"),
            oscr_sd=("oscr", "std"),
            known_macro_f1_mean=("known_macro_f1", "mean"),
            known_macro_f1_sd=("known_macro_f1", "std"),
        )
        .reset_index()
    )
    closed_summary.to_csv(OUT / "backbone_closed_summary.csv", index=False)
    open_summary.to_csv(OUT / "backbone_open_summary.csv", index=False)

    paired_rows = []
    for metric in ["accuracy", "balanced_accuracy", "macro_f1"]:
        pivot = closed.pivot(index="seed", columns="backbone", values=metric)
        differences = pivot["DINOv3-S/16"].to_numpy() - pivot["DINOv2-S/14"].to_numpy()
        low, high = paired_interval(differences)
        paired_rows.append(
            {
                "metric": metric,
                "dino3_minus_dino2": float(np.mean(differences)),
                "ci95_low": low,
                "ci95_high": high,
                "wins": int(np.sum(differences > 0)),
                "ties": int(np.sum(differences == 0)),
                "pairs": len(differences),
            }
        )
    for metric in ["auroc", "aupr", "fpr95", "oscr", "known_macro_f1"]:
        pivot = open_seed.pivot(index="seed", columns="backbone", values=metric)
        differences = pivot["DINOv3-S/16"].to_numpy() - pivot["DINOv2-S/14"].to_numpy()
        low, high = paired_interval(differences)
        paired_rows.append(
            {
                "metric": metric,
                "dino3_minus_dino2": float(np.mean(differences)),
                "ci95_low": low,
                "ci95_high": high,
                "wins": int(np.sum(differences > 0)),
                "ties": int(np.sum(differences == 0)),
                "pairs": len(differences),
            }
        )
    pd.DataFrame(paired_rows).to_csv(OUT / "backbone_paired_comparison.csv", index=False)


def main() -> None:
    started = time.time()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    OUT.mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((PROJECT / "protocol.json").read_text(encoding="utf-8"))
    labels = np.load(protocol["data"]["labels"])
    splits = np.load(protocol["data"]["split"])
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol["formal"]["support_orders"].items()
    }
    support_union = sorted(
        {
            index
            for seed in SEEDS
            for class_id in range(6)
            for index in orders[seed][class_id][:SHOT]
        }
    )
    query_indices = splits["test"].astype(np.int64)
    all_indices = np.asarray(support_union + query_indices.tolist(), dtype=np.int64)
    traces = np.load(protocol["data"]["traces"], mmap_mode="r")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_backbone(device)
    index_to_row = {int(index): row for row, index in enumerate(all_indices)}
    query_rows = [index_to_row[int(index)] for index in query_indices]
    payloads: dict[str, dict[str, np.ndarray]] = {}
    cfg = common.screen_args(str(device))

    for view_position, view in enumerate(VIEWS):
        feature_values = cached_features(
            traces, all_indices, view, model, device
        )
        query = torch.from_numpy(
            np.asarray(feature_values[query_rows], dtype=np.float32)
        ).to(device)
        scope = np.empty((len(SEEDS), len(query_indices), 6), dtype=np.float32)
        memory = np.empty_like(scope)
        for seed_position, seed in enumerate(SEEDS):
            for class_id in range(6):
                support_ids = orders[seed][class_id][:SHOT]
                support_rows = [index_to_row[int(index)] for index in support_ids]
                support = torch.from_numpy(
                    np.asarray(feature_values[support_rows], dtype=np.float32)
                ).to(device)
                support = support.reshape(-1, support.shape[-1])
                torch.manual_seed(
                    71000 + view_position * 10000 + seed * 100 + class_id
                )
                pca = screen.fit_pca(
                    support, cfg.pca_variance, cfg.pca_rank_cap
                )
                scores = common.class_scores(query, support, pca)
                scope[seed_position, :, class_id] = scores["scope_mean"]
                memory[seed_position, :, class_id] = scores["memory_mean"]
            print(f"[{view}] scored seed={seed} K={SHOT}", flush=True)
        np.savez_compressed(
            SCORES / f"test_{view}_scores5_k16.npz",
            query_indices=query_indices,
            query_labels=labels[query_indices],
            seeds=np.asarray(SEEDS),
            shot=np.asarray([SHOT]),
            scope_mean=scope,
            memory_mean=memory,
        )
        payloads[view] = {"scope_mean": scope, "memory_mean": memory}
        del query, feature_values
        torch.cuda.empty_cache()

    dino3_closed, dino3_open = summarize_dinov3(
        payloads, labels[query_indices]
    )
    dino2_closed, dino2_open = load_dinov2_reference()
    closed = pd.concat([dino2_closed, dino3_closed], ignore_index=True)
    opened = pd.concat([dino2_open, dino3_open], ignore_index=True)
    write_summaries(closed, opened)

    weight_files = list(
        (ROOT / ".cache" / "huggingface" / "hub").glob(
            "models--timm--vit_small_patch16_dinov3.lvd1689m/**/*.safetensors"
        )
    )
    receipt = {
        "status": "complete",
        "purpose": "post-hoc focused backbone ablation",
        "backbones": {
            "reference": {
                "name": "DINOv2-S/14",
                "parameters": 22055712,
                "image_size": 168,
                "patch_size": 14,
                "token_grid": [12, 12],
            },
            "candidate": {
                "name": "DINOv3-S/16",
                "timm_model": MODEL_NAME,
                "parameters": sum(p.numel() for p in model.parameters()),
                "image_size": IMAGE_SIZE,
                "patch_size": 16,
                "token_grid": [IMAGE_SIZE // 16, IMAGE_SIZE // 16],
                "weights": [
                    {"path": str(path), "sha256": sha256(path)}
                    for path in weight_files
                ],
            },
        },
        "controlled_factors": {
            "views": VIEWS,
            "layers_zero_based": LAYERS,
            "support_seeds": SEEDS,
            "shot": SHOT,
            "query_split": "test",
            "query_count": len(query_indices),
            "pca_variance": cfg.pca_variance,
            "pca_rank_cap": cfg.pca_rank_cap,
            "fusion": "unweighted arithmetic mean of three SCOPE matrices",
            "unknown_score": "reshape64 memory distance",
            "gradient_updates_on_target_data": 0,
        },
        "limits": [
            "This is a post-hoc focused comparison at K=16, not a full replacement study.",
            "Five paired support seeds limit inferential precision.",
            (
                "Patch-token grid is matched at 12x12; input pixels differ because patch sizes differ."
                if IMAGE_SIZE == 192
                else "DINOv3 uses its native input size, so its patch-token grid is larger than DINOv2."
            ),
        ],
        "elapsed_seconds": time.time() - started,
    }
    (OUT / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
