from __future__ import annotations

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
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


ROOT = Path(r"C:\Users\rong")
SCREEN_DIR = ROOT / "paper" / "otdr_fewshot_screen_20261115"
PROJECT_DIR = ROOT / "paper" / "photonics_crossview_scope_20261116"
OUTPUT_DIR = PROJECT_DIR / "support_augmentation_quick_screen_20261118"
SOURCE_PROTOCOL = SCREEN_DIR / "protocol.json"
RESOLUTION_DIR = PROJECT_DIR / "resolution_quick_screen_20261117" / "size_168"
WEIGHT_PATH = ROOT / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"

sys.path.insert(0, str(SCREEN_DIR))
import run_screen as screen  # noqa: E402


REPRESENTATIONS = ["log_stft", "reshape64", "cwt"]
SCHEMES = ["none", "subspacead_rotation30", "radiocore_geometry10"]
AGGREGATORS = ["mean", "max", "tvar01", "tvar05", "tvar10"]
SEEDS = [0, 1, 2]
SHOTS = [1, 2, 4]
CLASS_COUNT = 6
IMAGE_SIZE = 168
QUERY_PER_CLASS = 30
PCA_VARIANCE = 0.99
PCA_RANK_CAP = 64
CALIBRATION_SAMPLE_CAP = 2048


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def experiment_args(device: str) -> SimpleNamespace:
    return SimpleNamespace(
        batch_size=24,
        image_size=IMAGE_SIZE,
        layers=[8, 9, 10, 11],
        pca_variance=PCA_VARIANCE,
        pca_rank_cap=PCA_RANK_CAP,
        device=device,
    )


def load_selection(labels: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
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
        [source_queries[labels[source_queries] == class_id][:QUERY_PER_CLASS]
         for class_id in range(CLASS_COUNT)]
    )
    return support_orders, np.asarray(support_indices, dtype=np.int64), query_indices


def load_base_features(
    traces: np.ndarray,
    feature_indices: np.ndarray,
    representation: str,
    model,
    device: torch.device,
) -> np.ndarray:
    feature_path = RESOLUTION_DIR / "features" / f"{representation}_mid_f16.npy"
    index_path = RESOLUTION_DIR / "features" / "indices.npy"
    if feature_path.exists() and index_path.exists():
        cached_indices = np.load(index_path)
        if np.array_equal(cached_indices, feature_indices):
            return np.load(feature_path, mmap_mode="r")
    mid, _ = screen.extract_features(
        traces,
        feature_indices,
        representation,
        model,
        experiment_args(str(device)),
        device,
    )
    cache_dir = OUTPUT_DIR / "base_features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "indices.npy", feature_indices)
    np.save(cache_dir / f"{representation}_mid_f16.npy", mid.astype(np.float16))
    return np.load(cache_dir / f"{representation}_mid_f16.npy", mmap_mode="r")


def subspace_angles(index: int) -> list[float]:
    # The paper specifies random rotations in [0, 345] but not their distribution.
    rng = np.random.default_rng(730000 + int(index))
    return rng.uniform(0.0, 345.0, size=30).astype(float).tolist()


def augment_one(image: torch.Tensor, scheme: str, index: int) -> torch.Tensor:
    variants = [image]
    if scheme == "subspacead_rotation30":
        variants.extend(
            TF.rotate(
                image,
                angle=angle,
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            )
            for angle in subspace_angles(index)
        )
    elif scheme == "radiocore_geometry10":
        for angle in (-22.5, -11.25, 11.25, 22.5):
            variants.append(
                TF.rotate(
                    image,
                    angle=angle,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.0,
                )
            )
        variants.append(TF.hflip(image))
        variants.append(TF.vflip(image))
        shift = int(round(0.1 * IMAGE_SIZE))
        for dx, dy in ((shift, shift), (-shift, shift), (-shift, -shift), (shift, -shift)):
            variants.append(
                TF.affine(
                    image,
                    angle=0.0,
                    translate=[dx, dy],
                    scale=1.0,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.0,
                )
            )
    else:
        raise ValueError(scheme)
    return torch.stack(variants)


@torch.inference_mode()
def extract_augmented_features(
    traces: np.ndarray,
    support_indices: np.ndarray,
    representation: str,
    scheme: str,
    model,
    device: torch.device,
) -> np.ndarray:
    cache_dir = OUTPUT_DIR / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "support_indices.npy"
    feature_path = cache_dir / f"{representation}_{scheme}_f16.npy"
    if feature_path.exists() and index_path.exists() and np.array_equal(
        np.load(index_path), support_indices
    ):
        return np.load(feature_path, mmap_mode="r")

    np.save(index_path, support_indices)
    variant_count = 31 if scheme == "subspacead_rotation30" else 11
    output = []
    amp = device.type == "cuda"
    # Four original traces yield at most 124 augmented images per forward pass.
    for start in range(0, len(support_indices), 4):
        batch_indices = support_indices[start:start + 4]
        originals = screen.make_images(
            traces[batch_indices], representation, IMAGE_SIZE, device
        )
        augmented = torch.cat(
            [augment_one(image, scheme, int(index))
             for image, index in zip(originals, batch_indices)],
            dim=0,
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            layers = model.get_intermediate_layers(augmented, n=[8, 9, 10, 11])
            features = F.normalize(torch.stack(layers).mean(dim=0).float(), dim=-1)
        features = features.reshape(len(batch_indices), variant_count, features.shape[1], features.shape[2])
        output.append(features.cpu().half().numpy())
        print(
            f"[extract] {representation} {scheme}: "
            f"{min(start + 4, len(support_indices))}/{len(support_indices)}",
            flush=True,
        )
    result = np.concatenate(output, axis=0)
    np.save(feature_path, result)
    return np.load(feature_path, mmap_mode="r")


def sampled_internal_memory_scale(
    support: torch.Tensor,
    sample_cap: int = CALIBRATION_SAMPLE_CAP,
) -> torch.Tensor:
    count = support.shape[0]
    if count <= sample_cap:
        return screen.internal_memory_scale(support)
    sampled_ids = torch.linspace(
        0, count - 1, sample_cap, device=support.device
    ).round().long().unique()
    distances = []
    for start in range(0, sampled_ids.numel(), 256):
        ids = sampled_ids[start:start + 256]
        similarity = support[ids] @ support.T
        similarity[torch.arange(ids.numel(), device=support.device), ids] = -float("inf")
        distances.append((2.0 - 2.0 * similarity.max(dim=1).values).clamp_min(0).sqrt())
    return torch.cat(distances).median().clamp_min(1e-4)


def score_tokens(
    query: torch.Tensor,
    support: torch.Tensor,
    pca_model,
) -> torch.Tensor:
    mean, basis, pca_scale = pca_model
    memory_scale = sampled_internal_memory_scale(support)
    parts = []
    for start in range(0, query.shape[0], 1024):
        q = query[start:start + 1024]
        centered = q - mean
        residual2 = centered.square().sum(dim=1)
        if basis.shape[1]:
            residual2 = residual2 - (centered @ basis).square().sum(dim=1)
        pca = residual2.clamp_min(0).sqrt() / pca_scale
        nearest_similarity = (q @ support.T).max(dim=1).values
        memory = (2.0 - 2.0 * nearest_similarity).clamp_min(0).sqrt() / memory_scale
        parts.append(torch.maximum(pca, memory))
    return torch.cat(parts)


def aggregate(values: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "mean":
        return values.mean(dim=1)
    if mode == "max":
        return values.max(dim=1).values
    fractions = {"tvar01": 0.01, "tvar05": 0.05, "tvar10": 0.10}
    count = max(1, math.ceil(values.shape[1] * fractions[mode]))
    return values.topk(count, dim=1).values.mean(dim=1)


@torch.inference_mode()
def score_view(
    base_features: np.ndarray,
    feature_indices: np.ndarray,
    support_indices: np.ndarray,
    query_indices: np.ndarray,
    augmented_features: dict[str, np.ndarray],
    support_orders: dict,
    scheme: str,
    device: torch.device,
) -> dict[tuple[int, int, str], np.ndarray]:
    base_row = {int(index): row for row, index in enumerate(feature_indices)}
    support_row = {int(index): row for row, index in enumerate(support_indices)}
    query_rows = [base_row[int(index)] for index in query_indices]
    query = torch.from_numpy(np.asarray(base_features[query_rows], dtype=np.float32)).to(device)
    n_query, n_tokens, dimension = query.shape
    query_flat = query.reshape(-1, dimension)
    matrices = {
        (seed, shot, aggregator): np.zeros((n_query, CLASS_COUNT), dtype=np.float32)
        for seed in SEEDS for shot in SHOTS for aggregator in AGGREGATORS
    }

    for seed in SEEDS:
        for shot in SHOTS:
            for class_id in range(CLASS_COUNT):
                support_ids = support_orders[seed][class_id][:shot]
                if scheme == "none":
                    rows = [base_row[int(index)] for index in support_ids]
                    support = torch.from_numpy(
                        np.asarray(base_features[rows], dtype=np.float32)
                    ).to(device).reshape(-1, dimension)
                else:
                    rows = [support_row[int(index)] for index in support_ids]
                    support = torch.from_numpy(
                        np.asarray(augmented_features[scheme][rows], dtype=np.float32)
                    ).to(device).reshape(-1, dimension)
                torch.manual_seed(900000 + seed * 100 + shot * 10 + class_id)
                pca_model = screen.fit_pca(support, PCA_VARIANCE, PCA_RANK_CAP)
                values = score_tokens(query_flat, support, pca_model).reshape(n_query, n_tokens)
                for aggregator in AGGREGATORS:
                    matrices[(seed, shot, aggregator)][:, class_id] = (
                        aggregate(values, aggregator).cpu().numpy()
                    )
            print(f"[score] {scheme} seed={seed} K={shot}", flush=True)
    return matrices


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


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(["scheme", "aggregator", "method", "shot"])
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


def paired_deltas(raw: pd.DataFrame) -> pd.DataFrame:
    baseline = raw[
        (raw["scheme"] == "none")
        & (raw["aggregator"] == "mean")
        & (raw["method"] == "CrossView-SCOPE")
    ][["seed", "shot", "macro_f1"]].rename(columns={"macro_f1": "baseline_macro_f1"})
    candidate = raw[raw["method"].isin(["SCOPE-STFT+reshape", "CrossView-SCOPE"])].merge(
        baseline, on=["seed", "shot"], how="left"
    )
    candidate["delta_macro_f1"] = candidate["macro_f1"] - candidate["baseline_macro_f1"]
    return (
        candidate.groupby(["scheme", "aggregator", "method", "shot"])
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            delta_mean=("delta_macro_f1", "mean"),
            delta_sd=("delta_macro_f1", "std"),
            improved_seeds=("delta_macro_f1", lambda x: int((x > 0).sum())),
            tied_seeds=("delta_macro_f1", lambda x: int(np.isclose(x, 0).sum())),
        )
        .reset_index()
    )


def main() -> None:
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    traces_path = Path(source["data"]["traces_path"])
    labels_path = Path(source["data"]["labels_path"])
    traces = np.load(traces_path, mmap_mode="r")
    labels = np.load(labels_path)
    support_orders, support_indices, query_indices = load_selection(labels)
    feature_indices = np.concatenate([support_indices, query_indices])
    query_labels = labels[query_indices]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = screen.load_backbone(device)

    protocol = {
        "purpose": "rapid paired validation screen of support augmentation and low-K token aggregation",
        "test_split_used": False,
        "gradient_updates_on_otdr": 0,
        "data": {
            "traces_path": str(traces_path),
            "labels_path": str(labels_path),
            "support_source": "fixed training split",
            "query_source": "fixed balanced validation subset",
            "query_per_class": QUERY_PER_CLASS,
            "support_indices": support_indices.tolist(),
            "query_indices": query_indices.tolist(),
            "support_orders": support_orders,
        },
        "backbone": {
            "name": "frozen DINOv2-S/14",
            "weights_sha256": sha256(WEIGHT_PATH),
            "image_size": IMAGE_SIZE,
            "layers_zero_based": [8, 9, 10, 11],
        },
        "support_augmentation": {
            "none": "original support images only",
            "subspacead_rotation30": {
                "variants_per_support": 31,
                "rule": "original plus 30 independent continuous-uniform rotations in [0, 345] degrees",
                "random_seed": "730000 + dataset index",
                "transfer_limit": "mechanical image-domain transfer; arbitrary 2-D rotation is not an OTDR physical invariance",
            },
            "radiocore_geometry10": {
                "variants_per_support": 11,
                "rule": "original plus four rotations (+/-11.25, +/-22.5 deg), H/V flips, and four diagonal +/-10% translations",
                "composition": "each operation is applied separately; the paper lists the operation set but does not specify a composition schedule",
                "transfer_limit": "mechanical image-domain transfer; flips and 2-D translations are not asserted as OTDR physical invariances",
            },
            "application_point": "after OTDR-to-image conversion and before DINO feature extraction; query images are not augmented",
        },
        "aggregation": {
            "mean": "current CrossView-SCOPE rule",
            "max": "RadioCore image-level rule",
            "tvar01": "SubspaceAD top-tail 1% rule",
            "tvar05": "sensitivity control",
            "tvar10": "sensitivity control",
        },
        "scoring": {
            "method": "SCOPE max of calibrated PCA residual and nearest-support distance",
            "pca_variance": PCA_VARIANCE,
            "pca_rank_cap": PCA_RANK_CAP,
            "pca_seed": "900000 + support_seed*100 + K*10 + class_id",
            "memory_scale": "exact median leave-self-out NN for <=2048 tokens; deterministic 2048-token sample otherwise",
        },
        "limits": [
            "This is a three-seed rapid screen, not a final manuscript experiment.",
            "No null-hypothesis significance claim is made from three seeds.",
            "SubspaceAD and RadioCore solve one-class anomaly detection; their rules are components transferred to six-class OTDR classification here.",
            "The RadioCore paper uses RADIOv2.5-B and multi-scale descriptors; this screen keeps the current DINOv2-S backbone to isolate augmentation and aggregation.",
        ],
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    base_by_view: dict[str, np.ndarray] = {}
    augmented_by_view: dict[str, dict[str, np.ndarray]] = {}
    for representation in REPRESENTATIONS:
        base_by_view[representation] = load_base_features(
            traces, feature_indices, representation, model, device
        )
        augmented_by_view[representation] = {}
        for scheme in SCHEMES[1:]:
            augmented_by_view[representation][scheme] = extract_augmented_features(
                traces, support_indices, representation, scheme, model, device
            )

    rows = []
    for scheme in SCHEMES:
        scores_by_view = {}
        for representation in REPRESENTATIONS:
            print(f"[run] scheme={scheme} view={representation}", flush=True)
            scores_by_view[representation] = score_view(
                base_by_view[representation],
                feature_indices,
                support_indices,
                query_indices,
                augmented_by_view[representation],
                support_orders,
                scheme,
                device,
            )
        for seed in SEEDS:
            for shot in SHOTS:
                for aggregator in AGGREGATORS:
                    key = (seed, shot, aggregator)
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
                                "scheme": scheme,
                                "aggregator": aggregator,
                                "method": method,
                                "seed": seed,
                                "shot": shot,
                                **metrics(matrix, query_labels),
                            }
                        )
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / "raw.csv", index=False)

    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    paired = paired_deltas(raw)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    paired.to_csv(OUTPUT_DIR / "paired_vs_current.csv", index=False)
    best = (
        summary[summary["method"].isin(["SCOPE-STFT+reshape", "CrossView-SCOPE"])]
        .sort_values(["shot", "macro_f1_mean"], ascending=[True, False])
        .groupby("shot", as_index=False)
        .head(8)
    )
    best.to_csv(OUTPUT_DIR / "best_by_shot.csv", index=False)
    receipt = {
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "device": str(device),
        "raw_rows": len(raw),
        "summary_rows": len(summary),
        "artifacts": [
            "protocol.json",
            "raw.csv",
            "summary.csv",
            "paired_vs_current.csv",
            "best_by_shot.csv",
        ],
    }
    (OUTPUT_DIR / "receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
