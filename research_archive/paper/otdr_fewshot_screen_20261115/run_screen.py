from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(r"C:\Users\rong")
DATA_DIR = ROOT / "方案二_组合2" / "data_and_results" / "norm_dataset_6class"
SPLIT_PATH = ROOT / "方案二_组合2" / "data_and_results" / "fair_split_indices.npz"
WEIGHT_PATH = ROOT / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"
OUTPUT_DIR = ROOT / "paper" / "otdr_fewshot_screen_20261115"
CLASS_NAMES = ["car", "excavation", "manual_tapping", "road_breaker", "water", "noise"]
EVENT_LABELS = [0, 1, 2, 3, 4]
SHOTS = [1, 2, 4, 8, 16]
SEEDS = [0, 1, 2, 3, 4]
REPRESENTATIONS = ["log_stft", "cwt", "reshape64"]
AGGREGATORS = ["mean", "max", "tvar01", "tvar10"]
METHODS = [
    "subspace_pca",
    "memory_knn",
    "raw_sum",
    "calibrated_sum",
    "calibrated_geomean",
    "scope_max",
    "radiocore_style_memory",
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_protocol(args: argparse.Namespace, traces: np.ndarray, labels: np.ndarray, splits) -> dict:
    return {
        "study_type": "mechanism screening; not a final paper experiment",
        "gradient_updates_on_otdr": 0,
        "data": {
            "traces_path": str(DATA_DIR / "traces.npy"),
            "labels_path": str(DATA_DIR / "labels.npy"),
            "split_path": str(SPLIT_PATH),
            "shape": list(traces.shape),
            "dtype": str(traces.dtype),
            "class_names": CLASS_NAMES,
            "class_counts": np.bincount(labels, minlength=6).tolist(),
            "split_counts": {k: int(splits[k].size) for k in splits.files},
            "support_source": "fixed training split only",
            "query_source": "fixed balanced subset of validation split",
            "test_split_used": False,
        },
        "screen": {
            "shots": SHOTS,
            "seeds": SEEDS,
            "query_per_class": args.query_per_class,
            "representations": REPRESENTATIONS,
            "image_size": args.image_size,
            "dino_layers_zero_based": args.layers,
            "pca_variance_threshold": args.pca_variance,
            "pca_rank_cap": args.pca_rank_cap,
            "aggregators": AGGREGATORS,
            "methods": METHODS,
            "open_set": "leave one event class out; noise remains known",
        },
        "backbone": {
            "name": "DINOv2-S/14",
            "weights": str(WEIGHT_PATH),
            "weights_sha256": file_sha256(WEIGHT_PATH),
            "frozen": True,
            "subspace_baseline_scope": "SubspaceAD-style transfer, not an exact DINOv2-G reproduction",
            "memory_baseline_scope": "RadioCore-style full+pooled memory with DINOv2-S; official RADIO backbone unavailable",
        },
        "limits": [
            "No sampling-rate metadata are assumed; axes use sample index and normalized frequency.",
            "No point-level masks exist; this screen reports trace-level metrics only.",
            "The balanced validation subset is for rapid screening and cannot support final manuscript claims.",
            "The historical test split is not touched.",
        ],
    }


def select_indices(labels: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, query_per_class: int):
    support_orders: dict[int, dict[int, list[int]]] = {}
    support_union = set()
    for seed in SEEDS:
        rng = np.random.default_rng(41000 + seed)
        support_orders[seed] = {}
        for c in range(6):
            candidates = train_idx[labels[train_idx] == c].copy()
            rng.shuffle(candidates)
            chosen = candidates[: max(SHOTS)].astype(int).tolist()
            support_orders[seed][c] = chosen
            support_union.update(chosen)

    rng = np.random.default_rng(52026)
    query = []
    for c in range(6):
        candidates = val_idx[labels[val_idx] == c].copy()
        rng.shuffle(candidates)
        query.extend(candidates[:query_per_class].astype(int).tolist())
    return support_orders, np.asarray(sorted(support_union), dtype=np.int64), np.asarray(query, dtype=np.int64)


def normalize_traces(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=1, keepdim=True)
    return x / x.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)


def standardize_images(x: torch.Tensor) -> torch.Tensor:
    flat = x.flatten(1)
    mean = flat.mean(dim=1).view(-1, 1, 1)
    std = flat.std(dim=1).clamp_min(1e-6).view(-1, 1, 1)
    x = ((x - mean) / std).clamp(-3.0, 3.0)
    return (x + 3.0) / 6.0


def make_images(x_np: np.ndarray, representation: str, image_size: int, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(device)
    x = normalize_traces(x)
    if representation == "log_stft":
        window = torch.hann_window(128, device=device)
        z = torch.stft(x, n_fft=128, hop_length=32, win_length=128, window=window,
                       center=True, return_complex=True).abs()
        image = torch.log1p(z)
    elif representation == "reshape64":
        image = x.reshape(-1, 64, 64)
    elif representation == "cwt":
        x_cpu = x[:, ::4].detach().cpu().numpy()
        scales = np.geomspace(2.0, 96.0, 48)
        images = []
        for row in x_cpu:
            coeff, _ = pywt.cwt(row, scales, "cmor1.5-1.0")
            images.append(np.log1p(np.abs(coeff)).astype(np.float32))
        image = torch.from_numpy(np.stack(images)).to(device)
    else:
        raise ValueError(representation)
    image = F.interpolate(image.unsqueeze(1), size=(image_size, image_size), mode="bilinear", align_corners=False)
    image = standardize_images(image[:, 0])
    image = image.unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (image - mean) / std


def load_backbone(device: torch.device):
    model = timm.create_model(
        "vit_small_patch14_dinov2", pretrained=False, num_classes=0, dynamic_img_size=True
    )
    state = torch.load(WEIGHT_PATH, map_location="cpu", weights_only=True)
    state.pop("mask_token", None)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def extract_features(
    traces: np.ndarray,
    indices: np.ndarray,
    representation: str,
    model,
    args: argparse.Namespace,
    device: torch.device,
):
    mid_list, multi_list = [], []
    amp = device.type == "cuda"
    for start in range(0, len(indices), args.batch_size):
        batch_idx = indices[start:start + args.batch_size]
        images = make_images(traces[batch_idx], representation, args.image_size, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            layers = model.get_intermediate_layers(images, n=args.layers)
            mid = torch.stack(layers).mean(dim=0)
            side = int(round(math.sqrt(mid.shape[1])))
            fmap = mid.transpose(1, 2).reshape(mid.shape[0], mid.shape[2], side, side)
            pooled = F.avg_pool2d(fmap, kernel_size=3, stride=1, padding=1)
            pooled = pooled.flatten(2).transpose(1, 2)
            multi = torch.cat([mid, pooled], dim=-1)
            mid = F.normalize(mid.float(), dim=-1)
            multi = F.normalize(multi.float(), dim=-1)
        mid_list.append(mid.cpu().half().numpy())
        multi_list.append(multi.cpu().half().numpy())
        print(f"[{representation}] features {min(start + args.batch_size, len(indices))}/{len(indices)}", flush=True)
    return np.concatenate(mid_list), np.concatenate(multi_list)


def cached_features(
    traces: np.ndarray,
    all_indices: np.ndarray,
    representation: str,
    model,
    args: argparse.Namespace,
    device: torch.device,
):
    path = OUTPUT_DIR / "features" / f"{representation}_dino_vits14_screen.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not args.force_features:
        data = np.load(path)
        if np.array_equal(data["indices"], all_indices):
            print(f"Reusing {path}", flush=True)
            return data["mid"], data["multi"]
    mid, multi = extract_features(traces, all_indices, representation, model, args, device)
    np.savez_compressed(path, indices=all_indices, mid=mid, multi=multi)
    return mid, multi


def fit_pca(support: torch.Tensor, variance_threshold: float, rank_cap: int):
    mean = support.mean(dim=0)
    centered = support - mean
    q = min(rank_cap, support.shape[0] - 1, support.shape[1])
    if q < 1:
        basis = torch.empty((support.shape[1], 0), device=support.device)
    else:
        _, s, v = torch.pca_lowrank(centered, q=q, center=False, niter=3)
        explained = s.square()
        cumulative = torch.cumsum(explained, 0) / explained.sum().clamp_min(1e-12)
        rank = int(torch.searchsorted(cumulative, torch.tensor(variance_threshold, device=support.device)).item()) + 1
        basis = v[:, :min(rank, q)]
    residual = centered.square().sum(dim=1)
    if basis.shape[1]:
        residual = (residual - (centered @ basis).square().sum(dim=1)).clamp_min(0).sqrt()
    else:
        residual = residual.sqrt()
    pca_scale = residual.median().clamp_min(1e-4)
    return mean, basis, pca_scale


def internal_memory_scale(support: torch.Tensor) -> torch.Tensor:
    sim = support @ support.T
    sim.fill_diagonal_(-float("inf"))
    dist = (2.0 - 2.0 * sim.max(dim=1).values).clamp_min(0).sqrt()
    return dist.median().clamp_min(1e-4)


def token_scores(query: torch.Tensor, support: torch.Tensor, pca_model, chunk: int = 4096):
    mean, basis, pca_scale = pca_model
    memory_scale = internal_memory_scale(support)
    pca_parts, mem_parts = [], []
    for start in range(0, query.shape[0], chunk):
        q = query[start:start + chunk]
        centered = q - mean
        residual2 = centered.square().sum(dim=1)
        if basis.shape[1]:
            residual2 = residual2 - (centered @ basis).square().sum(dim=1)
        pca = residual2.clamp_min(0).sqrt()
        nearest_sim = (q @ support.T).max(dim=1).values
        memory = (2.0 - 2.0 * nearest_sim).clamp_min(0).sqrt()
        pca_parts.append(pca)
        mem_parts.append(memory)
    pca = torch.cat(pca_parts)
    memory = torch.cat(mem_parts)
    return {
        "subspace_pca": pca,
        "memory_knn": memory,
        "raw_sum": 0.5 * (pca + memory),
        "calibrated_sum": 0.5 * (pca / pca_scale + memory / memory_scale),
        "calibrated_geomean": torch.sqrt((pca / pca_scale) * (memory / memory_scale) + 1e-12),
        "scope_max": torch.maximum(pca / pca_scale, memory / memory_scale),
    }


def aggregate(tokens: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "mean":
        return tokens.mean(dim=1)
    if mode == "max":
        return tokens.max(dim=1).values
    if mode.startswith("tvar"):
        rho = 0.01 if mode == "tvar01" else 0.10
        k = max(1, math.ceil(tokens.shape[1] * rho))
        return tokens.topk(k, dim=1).values.mean(dim=1)
    raise ValueError(mode)


def fpr_at_95_tpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    hits = np.flatnonzero(tpr >= 0.95)
    return float(fpr[hits[0]]) if hits.size else 1.0


def oscr_score(y_known: np.ndarray, pred_known: np.ndarray, score_known: np.ndarray, score_unknown: np.ndarray) -> float:
    thresholds = np.unique(np.concatenate([score_known, score_unknown]))
    thresholds = np.concatenate(([-np.inf], thresholds, [np.inf]))
    correct = pred_known == y_known
    fpr, ccr = [], []
    for threshold in thresholds:
        fpr.append(np.mean(score_unknown <= threshold))
        ccr.append(np.mean(correct & (score_known <= threshold)))
    order = np.argsort(fpr)
    return float(np.trapezoid(np.asarray(ccr)[order], np.asarray(fpr)[order]))


def evaluate_score_matrix(scores: np.ndarray, query_labels: np.ndarray, known_classes: list[int]):
    subset = np.isin(query_labels, known_classes)
    class_array = np.asarray(known_classes)
    pred = class_array[np.argmin(scores[:, known_classes], axis=1)]
    minimum = np.min(scores[:, known_classes], axis=1)
    closed = {
        "accuracy": accuracy_score(query_labels[subset], pred[subset]),
        "balanced_accuracy": balanced_accuracy_score(query_labels[subset], pred[subset]),
        "macro_f1": f1_score(query_labels[subset], pred[subset], labels=known_classes, average="macro", zero_division=0),
    }
    return closed, pred, minimum


def run_configuration(
    mid: np.ndarray,
    multi: np.ndarray,
    feature_indices: np.ndarray,
    query_indices: np.ndarray,
    query_labels: np.ndarray,
    support_orders,
    representation: str,
    args: argparse.Namespace,
    device: torch.device,
):
    index_to_row = {int(idx): row for row, idx in enumerate(feature_indices)}
    q_rows = [index_to_row[int(i)] for i in query_indices]
    q_mid = torch.from_numpy(mid[q_rows].astype(np.float32)).to(device)
    q_multi = torch.from_numpy(multi[q_rows].astype(np.float32)).to(device)
    n_query, n_tokens, _ = q_mid.shape
    q_mid_flat = q_mid.reshape(-1, q_mid.shape[-1])
    q_multi_flat = q_multi.reshape(-1, q_multi.shape[-1])
    closed_rows, open_rows = [], []

    for seed in SEEDS:
        for shot in SHOTS:
            score_mats = {method: {agg: np.zeros((n_query, 6), dtype=np.float32) for agg in AGGREGATORS} for method in METHODS}
            for c in range(6):
                support_ids = support_orders[seed][c][:shot]
                rows = [index_to_row[int(i)] for i in support_ids]
                support_mid = torch.from_numpy(mid[rows].astype(np.float32)).to(device).reshape(-1, mid.shape[-1])
                support_multi = torch.from_numpy(multi[rows].astype(np.float32)).to(device).reshape(-1, multi.shape[-1])
                pca_model = fit_pca(support_mid, args.pca_variance, args.pca_rank_cap)
                scores = token_scores(q_mid_flat, support_mid, pca_model)
                radio_memory_scale = internal_memory_scale(support_multi)
                radio_parts = []
                for start in range(0, q_multi_flat.shape[0], 4096):
                    q = q_multi_flat[start:start + 4096]
                    sim = (q @ support_multi.T).max(dim=1).values
                    radio_parts.append((2.0 - 2.0 * sim).clamp_min(0).sqrt() / radio_memory_scale)
                scores["radiocore_style_memory"] = torch.cat(radio_parts)
                for method, values in scores.items():
                    values = values.reshape(n_query, n_tokens)
                    for agg in AGGREGATORS:
                        score_mats[method][agg][:, c] = aggregate(values, agg).detach().cpu().numpy()

            for method in METHODS:
                for agg in AGGREGATORS:
                    matrix = score_mats[method][agg]
                    closed, _, _ = evaluate_score_matrix(matrix, query_labels, list(range(6)))
                    closed_rows.append({
                        "representation": representation,
                        "method": method,
                        "aggregator": agg,
                        "seed": seed,
                        "shot": shot,
                        **closed,
                    })
                    for unknown in EVENT_LABELS:
                        known = [c for c in range(6) if c != unknown]
                        _, pred, minimum = evaluate_score_matrix(matrix, query_labels, known)
                        is_unknown = query_labels == unknown
                        y_binary = is_unknown.astype(int)
                        known_mask = ~is_unknown
                        open_rows.append({
                            "representation": representation,
                            "method": method,
                            "aggregator": agg,
                            "seed": seed,
                            "shot": shot,
                            "unknown_class": CLASS_NAMES[unknown],
                            "auroc": roc_auc_score(y_binary, minimum),
                            "aupr": average_precision_score(y_binary, minimum),
                            "fpr95": fpr_at_95_tpr(y_binary, minimum),
                            "oscr": oscr_score(query_labels[known_mask], pred[known_mask], minimum[known_mask], minimum[is_unknown]),
                            "known_macro_f1": f1_score(query_labels[known_mask], pred[known_mask], labels=known, average="macro", zero_division=0),
                        })
            print(f"[{representation}] evaluated seed={seed} shot={shot}", flush=True)
    return closed_rows, open_rows


def summarize(closed: pd.DataFrame, opened: pd.DataFrame):
    keys = ["representation", "method", "aggregator", "shot"]
    closed_summary = closed.groupby(keys).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"), balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    ).reset_index()
    open_seed = opened.groupby(keys + ["seed"]).agg(
        auroc=("auroc", "mean"), aupr=("aupr", "mean"), fpr95=("fpr95", "mean"),
        oscr=("oscr", "mean"), known_macro_f1=("known_macro_f1", "mean")
    ).reset_index()
    open_summary = open_seed.groupby(keys).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        aupr_mean=("aupr", "mean"), aupr_sd=("aupr", "std"),
        fpr95_mean=("fpr95", "mean"), fpr95_sd=("fpr95", "std"),
        oscr_mean=("oscr", "mean"), oscr_sd=("oscr", "std"),
        known_macro_f1_mean=("known_macro_f1", "mean"), known_macro_f1_sd=("known_macro_f1", "std"),
    ).reset_index()
    return closed_summary, open_summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-per-class", type=int, default=60)
    parser.add_argument("--image-size", type=int, default=168)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--layers", type=int, nargs="+", default=[8, 9, 10, 11])
    parser.add_argument("--pca-variance", type=float, default=0.99)
    parser.add_argument("--pca-rank-cap", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force-features", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    traces = np.load(DATA_DIR / "traces.npy", mmap_mode="r")
    labels = np.load(DATA_DIR / "labels.npy")
    splits = np.load(SPLIT_PATH)
    support_orders, support_union, query_indices = select_indices(
        labels, splits["train"], splits["validation"], args.query_per_class
    )
    all_indices = np.concatenate([support_union, query_indices])
    query_labels = labels[query_indices]
    protocol = make_protocol(args, traces, labels, splits)
    protocol["selected"] = {
        "support_union_count": int(support_union.size),
        "query_count": int(query_indices.size),
        "query_class_counts": np.bincount(query_labels, minlength=6).tolist(),
        "support_orders": support_orders,
        "query_indices": query_indices.tolist(),
    }
    protocol["environment"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "device_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    (OUTPUT_DIR / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_backbone(device)
    all_closed, all_open = [], []
    started = time.time()
    for representation in REPRESENTATIONS:
        mid, multi = cached_features(traces, all_indices, representation, model, args, device)
        closed, opened = run_configuration(
            mid, multi, all_indices, query_indices, query_labels, support_orders,
            representation, args, device,
        )
        all_closed.extend(closed)
        all_open.extend(opened)
        pd.DataFrame(all_closed).to_csv(OUTPUT_DIR / "closed_raw.csv", index=False)
        pd.DataFrame(all_open).to_csv(OUTPUT_DIR / "open_raw.csv", index=False)

    closed_df = pd.DataFrame(all_closed)
    open_df = pd.DataFrame(all_open)
    closed_summary, open_summary = summarize(closed_df, open_df)
    closed_summary.to_csv(OUTPUT_DIR / "closed_summary.csv", index=False)
    open_summary.to_csv(OUTPUT_DIR / "open_summary.csv", index=False)
    open_by_unknown = open_df.groupby(
        ["representation", "method", "aggregator", "shot", "unknown_class"]
    ).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        aupr_mean=("aupr", "mean"), fpr95_mean=("fpr95", "mean"),
        oscr_mean=("oscr", "mean"), known_macro_f1_mean=("known_macro_f1", "mean")
    ).reset_index()
    open_by_unknown.to_csv(OUTPUT_DIR / "open_by_unknown.csv", index=False)
    receipt = {
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "closed_rows": len(closed_df),
        "open_rows": len(open_df),
        "artifacts": [
            "protocol.json", "closed_raw.csv", "open_raw.csv", "closed_summary.csv",
            "open_summary.csv", "open_by_unknown.csv"
        ],
    }
    (OUTPUT_DIR / "run_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
