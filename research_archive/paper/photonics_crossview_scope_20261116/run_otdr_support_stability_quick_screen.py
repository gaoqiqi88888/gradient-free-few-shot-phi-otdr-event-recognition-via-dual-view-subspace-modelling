from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(r"C:\Users\rong")
PROJECT_DIR = ROOT / "paper" / "photonics_crossview_scope_20261116"
PREVIOUS_DIR = PROJECT_DIR / "support_augmentation_quick_screen_20261118"
OUTPUT_DIR = PROJECT_DIR / "otdr_support_stability_quick_screen_20261118"

sys.path.insert(0, str(PROJECT_DIR))
import run_support_augmentation_quick_screen as previous  # noqa: E402


REPRESENTATIONS = previous.REPRESENTATIONS
SEEDS = previous.SEEDS
SHOTS = previous.SHOTS
CLASS_COUNT = previous.CLASS_COUNT
IMAGE_SIZE = previous.IMAGE_SIZE
AGGREGATORS = ["mean", "tvar10"]
SHIFT_VALUES = [16, -16, 32, -32, 64, -64, 128, -128]
SCHEMES = [
    "none",
    "radiocore_rotation4",
    "radiocore_flips2",
    "radiocore_translation4",
    "radiocore_all10",
    "otdr_shift4",
    "otdr_shift8",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def shift_non_circular(trace: np.ndarray, shift: int) -> np.ndarray:
    result = np.zeros_like(trace)
    if shift > 0:
        result[shift:] = trace[:-shift]
    elif shift < 0:
        amount = -shift
        result[:-amount] = trace[amount:]
    else:
        result[:] = trace
    return result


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
    for start in range(0, len(support_indices), 4):
        batch_indices = support_indices[start:start + 4]
        variant_traces = []
        for index in batch_indices:
            trace = np.asarray(traces[int(index)], dtype=np.float32)
            variant_traces.append(trace.copy())
            variant_traces.extend(shift_non_circular(trace, shift) for shift in SHIFT_VALUES)
        images = previous.screen.make_images(
            np.stack(variant_traces), representation, IMAGE_SIZE, device
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            layers = model.get_intermediate_layers(images, n=[8, 9, 10, 11])
            features = F.normalize(torch.stack(layers).mean(dim=0).float(), dim=-1)
        features = features.reshape(
            len(batch_indices), 1 + len(SHIFT_VALUES), features.shape[1], features.shape[2]
        )
        output.append(features.cpu().half().numpy())
        print(
            f"[extract-shift] {representation}: "
            f"{min(start + 4, len(support_indices))}/{len(support_indices)}",
            flush=True,
        )
    result = np.concatenate(output, axis=0)
    np.save(feature_path, result)
    return np.load(feature_path, mmap_mode="r")


def build_scheme_features(
    base_features: np.ndarray,
    feature_indices: np.ndarray,
    support_indices: np.ndarray,
    radio_features: np.ndarray,
    shift_features: np.ndarray,
) -> dict[str, np.ndarray]:
    base_row = {int(index): row for row, index in enumerate(feature_indices)}
    base_support = np.asarray(
        base_features[[base_row[int(index)] for index in support_indices]], dtype=np.float16
    )[:, None]
    return {
        "none": base_support,
        "radiocore_rotation4": radio_features[:, [0, 1, 2, 3, 4]],
        "radiocore_flips2": radio_features[:, [0, 5, 6]],
        "radiocore_translation4": radio_features[:, [0, 7, 8, 9, 10]],
        "radiocore_all10": radio_features,
        "otdr_shift4": shift_features[:, :5],
        "otdr_shift8": shift_features,
    }


def normalize_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def stability_weights(
    scheme_features: dict[str, dict[str, np.ndarray]],
    support_indices: np.ndarray,
    support_orders: dict,
    scheme: str,
) -> tuple[dict[tuple[int, int], np.ndarray], list[dict]]:
    support_row = {int(index): row for row, index in enumerate(support_indices)}
    descriptors = {}
    for representation in REPRESENTATIONS:
        features = np.asarray(scheme_features[representation][scheme], dtype=np.float32)
        descriptors[representation] = normalize_rows(features.mean(axis=2))

    weights_by_key = {}
    rows = []
    for seed in SEEDS:
        for shot in SHOTS:
            separation = np.zeros((len(REPRESENTATIONS), CLASS_COUNT), dtype=np.float64)
            drift = np.zeros_like(separation)
            for view_id, representation in enumerate(REPRESENTATIONS):
                desc = descriptors[representation]
                centers = []
                selected_rows = []
                for class_id in range(CLASS_COUNT):
                    ids = support_orders[seed][class_id][:shot]
                    indices = [support_row[int(index)] for index in ids]
                    selected_rows.append(indices)
                    center = normalize_rows(desc[indices, 0].mean(axis=0, keepdims=True))[0]
                    centers.append(center)
                centers = np.stack(centers)
                for class_id in range(CLASS_COUNT):
                    other = [c for c in range(CLASS_COUNT) if c != class_id]
                    separation[view_id, class_id] = np.median(
                        1.0 - centers[other] @ centers[class_id]
                    )
                    indices = selected_rows[class_id]
                    original = desc[indices, 0]
                    augmented = desc[indices, 1:]
                    per_variant_drift = 1.0 - np.sum(
                        augmented * original[:, None, :], axis=-1
                    )
                    drift[view_id, class_id] = np.median(per_variant_drift)
            ratio = separation / np.maximum(drift, 1e-6)
            weights = ratio / np.maximum(ratio.sum(axis=0, keepdims=True), 1e-12)
            weights_by_key[(seed, shot)] = weights
            for view_id, representation in enumerate(REPRESENTATIONS):
                for class_id in range(CLASS_COUNT):
                    rows.append(
                        {
                            "scheme": scheme,
                            "seed": seed,
                            "shot": shot,
                            "class_id": class_id,
                            "representation": representation,
                            "separation": separation[view_id, class_id],
                            "augmentation_drift": drift[view_id, class_id],
                            "reliability_ratio": ratio[view_id, class_id],
                            "weight": weights[view_id, class_id],
                        }
                    )
    return weights_by_key, rows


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


def paired_summary(raw: pd.DataFrame) -> pd.DataFrame:
    baseline = raw[
        (raw["scheme"] == "none")
        & (raw["aggregator"] == "mean")
        & (raw["method"] == "CrossView-SCOPE")
    ][["seed", "shot", "macro_f1"]].rename(columns={"macro_f1": "baseline_macro_f1"})
    paired = raw.merge(baseline, on=["seed", "shot"], how="left")
    paired["delta_macro_f1"] = paired["macro_f1"] - paired["baseline_macro_f1"]
    return (
        paired.groupby(["scheme", "aggregator", "method", "shot"])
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
    source = json.loads(previous.SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    traces_path = Path(source["data"]["traces_path"])
    labels_path = Path(source["data"]["labels_path"])
    split_path = Path(source["data"]["split_path"])
    traces = np.load(traces_path, mmap_mode="r")
    labels = np.load(labels_path)
    support_orders, support_indices, query_indices = previous.load_selection(labels)
    feature_indices = np.concatenate([support_indices, query_indices])
    query_labels = labels[query_indices]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = previous.screen.load_backbone(device)

    base_by_view = {}
    scheme_features: dict[str, dict[str, np.ndarray]] = {}
    for representation in REPRESENTATIONS:
        base = previous.load_base_features(
            traces, feature_indices, representation, model, device
        )
        radio = np.load(
            PREVIOUS_DIR / "features" / f"{representation}_radiocore_geometry10_f16.npy",
            mmap_mode="r",
        )
        shifts = extract_shift_features(
            traces, support_indices, representation, model, device
        )
        base_by_view[representation] = base
        scheme_features[representation] = build_scheme_features(
            base, feature_indices, support_indices, radio, shifts
        )

    protocol = {
        "purpose": "rapid operation attribution and training-free support-stability fusion screen",
        "gradient_updates_on_otdr": 0,
        "test_split_used": False,
        "data": {
            "traces_path": str(traces_path),
            "labels_path": str(labels_path),
            "split_path": str(split_path),
            "support_source": "fixed training split",
            "query_source": "fixed balanced validation subset",
            "query_per_class": previous.QUERY_PER_CLASS,
            "support_indices": support_indices.tolist(),
            "query_indices": query_indices.tolist(),
            "support_orders": support_orders,
        },
        "backbone": {
            "name": "frozen DINOv2-S/14",
            "weights_sha256": sha256(previous.WEIGHT_PATH),
            "image_size": IMAGE_SIZE,
            "layers_zero_based": [8, 9, 10, 11],
        },
        "schemes": {
            "none": "original support only",
            "radiocore_rotation4": "original plus +/-11.25 and +/-22.5 degree image rotations",
            "radiocore_flips2": "original plus horizontal and vertical image flips",
            "radiocore_translation4": "original plus four diagonal image translations of approximately 10%",
            "radiocore_all10": "original plus all ten RadioCore-style single-operation views",
            "otdr_shift4": "original plus non-circular raw-trace shifts of +/-16 and +/-32 samples",
            "otdr_shift8": "original plus non-circular raw-trace shifts of +/-16, +/-32, +/-64, and +/-128 samples",
        },
        "otdr_shift": {
            "application_point": "raw support trace before per-trace normalization and image conversion",
            "padding": "zeros; no circular wrap-around",
            "query_augmentation": False,
            "physical_scope": "models modest event-position/onset variation in sample coordinates; no physical sampling rate is assumed",
        },
        "stability_weight": {
            "descriptor": "L2-normalized mean DINO patch descriptor per support view",
            "separation": "median cosine distance from each class support centroid to the other five class centroids",
            "drift": "median cosine distance between each original support descriptor and its shifted variants",
            "reliability": "separation / max(drift, 1e-6)",
            "fusion": "class-specific reliability normalized across log-STFT, reshape, and CWT; no fitted parameters",
        },
        "aggregators": AGGREGATORS,
        "shots": SHOTS,
        "support_seeds": SEEDS,
        "limits": [
            "Three support seeds and 30 validation queries per class are used for rapid screening only.",
            "The RadioCore operation subsets are mechanical image-domain transfers, not asserted OTDR invariances.",
            "The stability formula is newly screened here and is not yet a locked manuscript method.",
            "No significance claim is made from three support seeds.",
        ],
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    all_scores = {}
    rows = []
    for scheme in SCHEMES:
        all_scores[scheme] = {}
        for representation in REPRESENTATIONS:
            print(f"[score-run] {scheme} {representation}", flush=True)
            all_scores[scheme][representation] = previous.score_view(
                base_by_view[representation],
                feature_indices,
                support_indices,
                query_indices,
                {scheme: scheme_features[representation][scheme]},
                support_orders,
                scheme,
                device,
            )
        for seed in SEEDS:
            for shot in SHOTS:
                for aggregator in AGGREGATORS:
                    key = (seed, shot, aggregator)
                    matrices = {
                        "SCOPE-log-STFT": all_scores[scheme]["log_stft"][key],
                        "SCOPE-reshape": all_scores[scheme]["reshape64"][key],
                        "SCOPE-CWT": all_scores[scheme]["cwt"][key],
                    }
                    matrices["SCOPE-STFT+reshape"] = 0.5 * (
                        matrices["SCOPE-log-STFT"] + matrices["SCOPE-reshape"]
                    )
                    matrices["CrossView-SCOPE"] = sum(
                        matrices[name]
                        for name in ["SCOPE-log-STFT", "SCOPE-reshape", "SCOPE-CWT"]
                    ) / 3.0
                    for method, matrix in matrices.items():
                        rows.append(
                            {
                                "scheme": scheme,
                                "aggregator": aggregator,
                                "method": method,
                                "seed": seed,
                                "shot": shot,
                                **previous.metrics(matrix, query_labels),
                            }
                        )

    weight_rows = []
    for scheme in ["otdr_shift4", "otdr_shift8"]:
        weights_by_key, diagnostics = stability_weights(
            scheme_features, support_indices, support_orders, scheme
        )
        weight_rows.extend(diagnostics)
        for seed in SEEDS:
            for shot in SHOTS:
                weights = weights_by_key[(seed, shot)]
                for aggregator in AGGREGATORS:
                    key = (seed, shot, aggregator)
                    matrix = np.zeros_like(all_scores[scheme]["log_stft"][key])
                    for view_id, representation in enumerate(REPRESENTATIONS):
                        matrix += all_scores[scheme][representation][key] * weights[view_id][None, :]
                    rows.append(
                        {
                            "scheme": scheme,
                            "aggregator": aggregator,
                            "method": "StabilityWeighted-SCOPE",
                            "seed": seed,
                            "shot": shot,
                            **previous.metrics(matrix, query_labels),
                        }
                    )

    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    paired = paired_summary(raw)
    weights = pd.DataFrame(weight_rows)
    raw.to_csv(OUTPUT_DIR / "raw.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    paired.to_csv(OUTPUT_DIR / "paired_vs_current.csv", index=False)
    weights.to_csv(OUTPUT_DIR / "stability_weights.csv", index=False)
    best = (
        summary.sort_values(["shot", "macro_f1_mean"], ascending=[True, False])
        .groupby("shot", as_index=False)
        .head(12)
    )
    best.to_csv(OUTPUT_DIR / "best_by_shot.csv", index=False)
    receipt = {
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "device": str(device),
        "raw_rows": len(raw),
        "summary_rows": len(summary),
        "weight_rows": len(weights),
        "artifacts": [
            "protocol.json",
            "raw.csv",
            "summary.csv",
            "paired_vs_current.csv",
            "stability_weights.csv",
            "best_by_shot.csv",
        ],
    }
    (OUTPUT_DIR / "receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
