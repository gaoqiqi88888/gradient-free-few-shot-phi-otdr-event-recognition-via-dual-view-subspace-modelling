from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from torch import nn


ROOT = Path(r"C:\Users\rong")
FORMAL_DIR = ROOT / "paper" / "otdr_fewshot_formal_20261115"
PROJECT_DIR = ROOT / "paper" / "photonics_crossview_scope_20261116"
MODEL_DIR = ROOT / "方案二_组合2" / "code"
OUTPUT_DIR = PROJECT_DIR / "k16_supervised_baselines_20261118"

sys.path.insert(0, str(FORMAL_DIR))
sys.path.insert(0, str(MODEL_DIR))
import formal_common as common  # noqa: E402
from models_scheme2 import CLWTNetReimpl, CNNLSTM, YOLOA30Reimpl  # noqa: E402


SHOT = 16
SEEDS = [0, 1, 2, 3, 4]
UPDATES = 300
MODEL_BUILDERS = {
    "CNN-LSTM": CNNLSTM,
    "YOLO-A30-inspired-local": YOLOA30Reimpl,
    "CLWTNet-inspired-local": CLWTNetReimpl,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=1, keepdim=True)
    return x / x.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)


def train_model(
    builder,
    traces: np.ndarray,
    labels: np.ndarray,
    support_indices: list[int],
    seed: int,
    device: torch.device,
) -> nn.Module:
    training_seed = 70000 + seed * 10 + SHOT
    torch.manual_seed(training_seed)
    torch.cuda.manual_seed_all(training_seed)
    random.seed(training_seed)
    np.random.seed(training_seed)
    model = builder(num_classes=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    by_class = {
        class_id: np.asarray(
            [index for index in support_indices if labels[index] == class_id],
            dtype=np.int64,
        )
        for class_id in range(6)
    }
    if any(len(indices) != SHOT for indices in by_class.values()):
        raise RuntimeError("support set is not exactly 16 samples per class")
    generator = np.random.default_rng(71000 + seed * 10 + SHOT)
    history = []
    model.train()
    for update in range(UPDATES):
        batch_indices, batch_labels = [], []
        per_class = max(2, math.ceil(64 / 6))
        for class_id in range(6):
            chosen = generator.choice(by_class[class_id], size=per_class, replace=True)
            batch_indices.extend(chosen.tolist())
            batch_labels.extend([class_id] * per_class)
        order = generator.permutation(len(batch_indices))[:64]
        indices = np.asarray(batch_indices, dtype=np.int64)[order]
        x = torch.from_numpy(np.asarray(traces[indices], dtype=np.float32)).to(device)
        x = normalize(x)
        amplitude = torch.empty((len(order), 1), device=device).uniform_(0.9, 1.1)
        x = x * amplitude + torch.randn_like(x) * 0.02
        y = torch.tensor(
            np.asarray(batch_labels, dtype=np.int64)[order],
            dtype=torch.long,
            device=device,
        )
        fraction = update / max(UPDATES - 1, 1)
        learning_rate = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * fraction))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        logits = model(x.unsqueeze(1))
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if update in (0, 49, 99, 149, 199, 249, 299):
            history.append(
                {
                    "update": update + 1,
                    "loss": float(loss.detach().cpu()),
                    "learning_rate": learning_rate,
                    "gradient_norm_before_clip": float(gradient_norm.detach().cpu()),
                }
            )
    return model, history


@torch.inference_mode()
def predict(
    model: nn.Module,
    traces: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predictions = []
    for start in range(0, len(indices), 256):
        x = torch.from_numpy(
            np.asarray(traces[indices[start : start + 256]], dtype=np.float32)
        ).to(device)
        x = normalize(x)
        predictions.append(model(x.unsqueeze(1)).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def evaluate(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(truth, prediction),
        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
        "macro_f1": f1_score(
            truth,
            prediction,
            labels=list(range(6)),
            average="macro",
            zero_division=0,
        ),
    }


def paired_comparisons(raw: pd.DataFrame, crossview: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in ("validation", "test"):
        reference = crossview[
            (crossview["split"] == split)
            & (crossview["method"] == "CrossView-SCOPE")
            & (crossview["shot"] == SHOT)
        ][["seed", "macro_f1"]].rename(columns={"macro_f1": "crossview_macro_f1"})
        for method, group in raw[raw["split"] == split].groupby("method"):
            paired = group.merge(reference, on="seed", how="inner")
            delta = paired["crossview_macro_f1"] - paired["macro_f1"]
            count = len(delta)
            standard_error = delta.std(ddof=1) / math.sqrt(count)
            critical = stats.t.ppf(0.975, df=count - 1)
            result = stats.ttest_1samp(delta, popmean=0.0)
            rows.append(
                {
                    "split": split,
                    "reference": "CrossView-SCOPE",
                    "baseline": method,
                    "paired_seeds": count,
                    "crossview_macro_f1_mean": paired["crossview_macro_f1"].mean(),
                    "baseline_macro_f1_mean": paired["macro_f1"].mean(),
                    "delta_macro_f1_mean": delta.mean(),
                    "delta_macro_f1_sd": delta.std(ddof=1),
                    "delta_ci95_low": delta.mean() - critical * standard_error,
                    "delta_ci95_high": delta.mean() + critical * standard_error,
                    "paired_t_p_two_sided": result.pvalue,
                    "crossview_improved_seeds": int((delta > 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    labels = np.load(common.DATA_DIR / "labels.npy")
    splits = np.load(common.SPLIT_PATH)
    formal_protocol = common.load_protocol()
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in formal_protocol["formal"]["support_orders"].items()
    }
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")

    protocol = {
        "purpose": "same-label-budget K=16 supervised baseline validation",
        "data": {
            "traces": str(common.DATA_DIR / "traces.npy"),
            "labels": str(common.DATA_DIR / "labels.npy"),
            "split": str(common.SPLIT_PATH),
            "support_source": "fixed training split",
            "support_seeds": SEEDS,
            "shots_per_class": SHOT,
            "classes": common.CLASS_NAMES,
            "labelled_traces_per_model": SHOT * 6,
            "support_orders": {
                str(seed): {
                    str(class_id): orders[seed][class_id][:SHOT]
                    for class_id in range(6)
                }
                for seed in SEEDS
            },
            "evaluation_splits": {
                split: int(len(splits[split])) for split in ("validation", "test")
            },
        },
        "training": {
            "optimizer": "AdamW",
            "updates": UPDATES,
            "batch_size": 64,
            "balanced_sampling_with_replacement": True,
            "initial_learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "schedule": "cosine per update",
            "gradient_clip_norm": 1.0,
            "normalization": "per-trace zero mean and RMS scaling",
            "augmentation": "amplitude U(0.9,1.1) plus Gaussian noise SD 0.02",
            "checkpoint_selection": "none; final update",
            "early_stopping": False,
            "determinism": "torch deterministic algorithms enabled; cuDNN benchmark disabled",
            "protocol_match": "matches the existing FewShot-1D-CNN training function",
        },
        "models": {
            "CNN-LSTM": {
                "parameters": sum(p.numel() for p in CNNLSTM().parameters()),
                "status": "generic local supervised baseline",
            },
            "YOLO-A30-inspired-local": {
                "parameters": sum(p.numel() for p in YOLOA30Reimpl().parameters()),
                "input": "4096 samples reshaped to 64x64",
                "status": "independent local reimplementation; not an official reproduction",
            },
            "CLWTNet-inspired-local": {
                "parameters": sum(p.numel() for p in CLWTNetReimpl().parameters()),
                "input": "fixed Haar decomposition followed by multi-scale 1-D convolution",
                "status": "independent local reimplementation; not an official reproduction",
            },
        },
        "provenance": {
            "formal_protocol_sha256": sha256(FORMAL_DIR / "protocol.json"),
            "model_source": str(MODEL_DIR / "models_scheme2.py"),
            "model_source_sha256": sha256(MODEL_DIR / "models_scheme2.py"),
        },
        "limits": [
            "The comparison is between local implementations under one protocol.",
            "YOLO-A30 and CLWTNet labels do not imply exact reproduction of original unpublished code.",
            "Five support seeds limit nonparametric significance resolution; the exact two-sided sign-flip minimum is 0.0625.",
            "The historical test split had already been used in earlier projects and is not globally untouched.",
        ],
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows, per_class_rows, histories = [], [], []
    for method, builder in MODEL_BUILDERS.items():
        for seed in SEEDS:
            support = [
                index
                for class_id in range(6)
                for index in orders[seed][class_id][:SHOT]
            ]
            model, history = train_model(
                builder, traces, labels, support, seed, device
            )
            for record in history:
                histories.append({"method": method, "seed": seed, **record})
            for split in ("validation", "test"):
                indices = splits[split].astype(np.int64)
                truth = labels[indices]
                prediction = predict(model, traces, indices, device)
                rows.append(
                    {
                        "split": split,
                        "method": method,
                        "seed": seed,
                        "shot": SHOT,
                        "training_samples": len(support),
                        "optimizer_updates": UPDATES,
                        **evaluate(truth, prediction),
                    }
                )
                precision, recall, class_f1, class_support = precision_recall_fscore_support(
                    truth,
                    prediction,
                    labels=list(range(6)),
                    zero_division=0,
                )
                for class_id, class_name in enumerate(common.CLASS_NAMES):
                    per_class_rows.append(
                        {
                            "split": split,
                            "method": method,
                            "seed": seed,
                            "shot": SHOT,
                            "class_id": class_id,
                            "class_name": class_name,
                            "support": int(class_support[class_id]),
                            "precision": precision[class_id],
                            "recall": recall[class_id],
                            "f1": class_f1[class_id],
                        }
                    )
            print(f"[k16-baseline] {method} seed={seed} complete", flush=True)
            del model
            torch.cuda.empty_cache()

    raw = pd.DataFrame(rows)
    per_class = pd.DataFrame(per_class_rows)
    history_frame = pd.DataFrame(histories)
    summary = (
        raw.groupby(["split", "method", "shot", "training_samples", "optimizer_updates"])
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
    per_class_summary = (
        per_class.groupby(["split", "method", "shot", "class_id", "class_name", "support"])
        .agg(
            precision_mean=("precision", "mean"),
            precision_sd=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
        )
        .reset_index()
    )
    crossview = pd.read_csv(FORMAL_DIR / "unified_closed_raw.csv")
    existing_1dcnn = pd.read_csv(FORMAL_DIR / "fewshot_1dcnn_closed_raw.csv")
    existing_1dcnn = existing_1dcnn[existing_1dcnn["shot"] == SHOT].copy()
    paired_input = pd.concat(
        [raw, existing_1dcnn], ignore_index=True, sort=False
    )
    paired = paired_comparisons(paired_input, crossview)

    crossview_rows = crossview[
        (crossview["method"] == "CrossView-SCOPE")
        & (crossview["shot"] == SHOT)
        & (crossview["seed"].isin(SEEDS))
    ].copy()
    crossview_rows["training_samples"] = SHOT * 6
    crossview_rows["optimizer_updates"] = 0
    existing_1dcnn["training_samples"] = SHOT * 6
    existing_1dcnn["optimizer_updates"] = UPDATES
    unified_raw = pd.concat(
        [
            crossview_rows[raw.columns],
            existing_1dcnn[raw.columns],
            raw,
        ],
        ignore_index=True,
    )
    unified_summary = (
        unified_raw.groupby(
            ["split", "method", "shot", "training_samples", "optimizer_updates"]
        )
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
    per_class.to_csv(OUTPUT_DIR / "per_class_raw.csv", index=False)
    per_class_summary.to_csv(OUTPUT_DIR / "per_class_summary.csv", index=False)
    paired.to_csv(OUTPUT_DIR / "paired_vs_crossview.csv", index=False)
    unified_raw.to_csv(OUTPUT_DIR / "unified_k16_raw.csv", index=False)
    unified_summary.to_csv(OUTPUT_DIR / "unified_k16_summary.csv", index=False)
    history_frame.to_csv(OUTPUT_DIR / "training_history_checkpoints.csv", index=False)
    receipt = {
        "status": "complete",
        "device": str(device),
        "models": list(MODEL_BUILDERS),
        "support_seeds": SEEDS,
        "shots_per_class": SHOT,
        "training_samples_per_model": SHOT * 6,
        "optimizer_updates_per_model": UPDATES,
        "trained_models": len(MODEL_BUILDERS) * len(SEEDS),
        "raw_rows": len(raw),
        "per_class_rows": len(per_class),
        "elapsed_seconds": time.time() - started,
        "artifacts": [
            "protocol.json",
            "raw.csv",
            "summary.csv",
            "per_class_raw.csv",
            "per_class_summary.csv",
            "paired_vs_crossview.csv",
            "unified_k16_raw.csv",
            "unified_k16_summary.csv",
            "training_history_checkpoints.csv",
        ],
    }
    (OUTPUT_DIR / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
