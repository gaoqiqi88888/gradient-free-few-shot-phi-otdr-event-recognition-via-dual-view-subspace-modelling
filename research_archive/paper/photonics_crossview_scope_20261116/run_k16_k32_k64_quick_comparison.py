from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(r"C:\Users\rong")
PROJECT_DIR = ROOT / "paper" / "photonics_crossview_scope_20261116"
FORMAL_DIR = ROOT / "paper" / "otdr_fewshot_formal_20261115"
OUTPUT_DIR = PROJECT_DIR / "k16_k32_k64_quick_comparison_20261118"
SHOTS = [16, 32, 64]
SEEDS = [0, 1, 2]
UPDATES = 300

sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(FORMAL_DIR))
import run_k32_quick_screen as scope_screen  # noqa: E402
import run_k16_supervised_baselines as supervised  # noqa: E402
from run_fewshot_1dcnn import Small1DCNN  # noqa: E402


def small_1dcnn_builder(num_classes: int = 6):
    return Small1DCNN(num_classes)


MODEL_BUILDERS = {
    "FewShot-1D-CNN": small_1dcnn_builder,
    **supervised.MODEL_BUILDERS,
}


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(
            ["method", "shot", "training_samples", "optimizer_updates"],
            sort=True,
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


def main() -> None:
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Reuse the verified frozen-feature implementation, changing only the
    # output location and the nested support sizes used by this screen.
    scope_screen.OUTPUT_DIR = OUTPUT_DIR / "scope"
    scope_screen.SHOTS = SHOTS
    scope_screen.SEEDS = SEEDS
    scope_screen.main()

    scope_protocol = json.loads(
        (scope_screen.OUTPUT_DIR / "protocol.json").read_text(encoding="utf-8")
    )
    orders = {
        int(seed): {
            int(class_id): [int(index) for index in indices]
            for class_id, indices in classes.items()
        }
        for seed, classes in scope_protocol["data"]["support_orders"].items()
    }
    query_indices = np.asarray(
        scope_protocol["data"]["query_indices"], dtype=np.int64
    )

    traces = np.load(supervised.common.DATA_DIR / "traces.npy", mmap_mode="r")
    labels = np.load(supervised.common.DATA_DIR / "labels.npy")
    truth = labels[query_indices]
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    rows = []
    for shot in SHOTS:
        supervised.SHOT = shot
        for method, builder in MODEL_BUILDERS.items():
            for seed in SEEDS:
                support = [
                    index
                    for class_id in range(6)
                    for index in orders[seed][class_id][:shot]
                ]
                model, _ = supervised.train_model(
                    builder, traces, labels, support, seed, device
                )
                prediction = supervised.predict(
                    model, traces, query_indices, device
                )
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "shot": shot,
                        "training_samples": shot * 6,
                        "optimizer_updates": UPDATES,
                        **supervised.evaluate(truth, prediction),
                    }
                )
                print(
                    f"[quick-supervised] {method} seed={seed} K={shot}",
                    flush=True,
                )
                del model
                torch.cuda.empty_cache()

    supervised_raw = pd.DataFrame(rows)
    scope_raw = pd.read_csv(scope_screen.OUTPUT_DIR / "raw.csv")
    scope_raw = scope_raw[scope_raw["method"] == "CrossView-SCOPE"].copy()
    scope_raw["training_samples"] = scope_raw["shot"] * 6
    scope_raw["optimizer_updates"] = 0
    raw = pd.concat(
        [
            scope_raw[supervised_raw.columns],
            supervised_raw,
        ],
        ignore_index=True,
    )
    summary = summarize(raw)
    raw.to_csv(OUTPUT_DIR / "raw.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

    protocol = {
        "purpose": "rapid paired K=16/32/64 label-budget comparison",
        "status": "exploratory screen; not a replacement for the five-seed full-split experiment",
        "data": {
            "dataset": str(supervised.common.DATA_DIR),
            "support_source": "fixed training split",
            "query_source": "fixed balanced validation subset",
            "classes": supervised.common.CLASS_NAMES,
            "shots_per_class": SHOTS,
            "labelled_samples": {str(shot): shot * 6 for shot in SHOTS},
            "support_seeds": SEEDS,
            "query_per_class": scope_protocol["data"]["query_per_class"],
            "query_count": len(query_indices),
            "nested_support": True,
        },
        "crossview_scope": {
            "otdr_gradient_updates": 0,
            "backbone": "frozen DINOv2-S/14",
            "views": scope_screen.VIEWS,
            "fusion": "unweighted arithmetic mean of class-distance matrices",
        },
        "supervised_baselines": {
            "models": list(MODEL_BUILDERS),
            "optimizer": "AdamW",
            "updates": UPDATES,
            "batch_size": 64,
            "same_update_budget_across_k": True,
            "augmentation": "amplitude U(0.9,1.1) plus Gaussian noise SD 0.02",
        },
        "limits": [
            "Only three support seeds and 30 validation queries per class are used.",
            "The test split is not used.",
            "YOLO-A30-inspired-local and CLWTNet-inspired-local are not official reproductions.",
            "Keeping 300 updates fixed isolates label-budget effects but does not tune each model at each K.",
        ],
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    receipt = {
        "status": "complete",
        "device_scope": "cuda:0" if torch.cuda.is_available() else "cpu",
        "device_supervised": str(device),
        "shots": SHOTS,
        "support_seeds": SEEDS,
        "query_count": len(query_indices),
        "trained_models": len(SHOTS) * len(SEEDS) * len(MODEL_BUILDERS),
        "raw_rows": len(raw),
        "elapsed_seconds": time.time() - started,
        "artifacts": ["protocol.json", "raw.csv", "summary.csv", "scope"],
    }
    (OUTPUT_DIR / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
