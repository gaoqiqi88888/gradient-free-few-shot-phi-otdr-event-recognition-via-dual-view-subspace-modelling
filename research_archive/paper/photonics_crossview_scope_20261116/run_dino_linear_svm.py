from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(r"C:\Users\rong")
SOURCE = ROOT / "paper" / "otdr_fewshot_formal_20261115"
OUT = ROOT / "paper" / "photonics_crossview_scope_20261116"
VIEWS = ["log_stft", "reshape64", "cwt"]
SHOTS = [1, 2, 4, 8, 16]
SEEDS = list(range(20))
CLASS_NAMES = ["car", "excavation", "manual_tapping", "road_breaker", "water", "noise"]


def fpr95(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)[::-1]
    y = labels[order]
    tpr = np.cumsum(y) / max(y.sum(), 1)
    fpr = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    valid = np.flatnonzero(tpr >= 0.95)
    return float(fpr[valid[0]]) if len(valid) else 1.0


def oscr(y_known: np.ndarray, pred_known: np.ndarray, score_known: np.ndarray, score_unknown: np.ndarray) -> float:
    thresholds = np.unique(np.concatenate([score_known, score_unknown]))
    correct = pred_known == y_known
    fpr_values, ccr_values = [0.0], [0.0]
    for threshold in thresholds:
        fpr_values.append(float(np.mean(score_unknown <= threshold)))
        ccr_values.append(float(np.mean(correct & (score_known <= threshold))))
    order = np.argsort(fpr_values)
    return float(np.trapezoid(np.asarray(ccr_values)[order], np.asarray(fpr_values)[order]))


def load_features() -> tuple[np.ndarray, np.ndarray]:
    pooled_views = []
    shared_indices = None
    for view in VIEWS:
        old_indices = np.load(SOURCE / "features" / f"{view}_indices.npy")
        old = np.load(SOURCE / "features" / f"{view}_mid_f16.npy", mmap_mode="r")
        new_indices = np.load(OUT / "missing_support_indices.npy")
        new = np.load(OUT / "features" / f"{view}_missing_mid_f16.npy", mmap_mode="r")
        indices = np.concatenate([old_indices, new_indices])
        matrix = np.concatenate([np.asarray(old, dtype=np.float32), np.asarray(new, dtype=np.float32)], axis=0).mean(axis=1)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
        if shared_indices is None:
            shared_indices = indices
        elif not np.array_equal(shared_indices, indices):
            raise RuntimeError("feature indices differ across views")
        pooled_views.append(matrix)
    return shared_indices, np.concatenate(pooled_views, axis=1)


def decision(model, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = model.decision_function(matrix)
    if values.ndim == 1:
        values = np.column_stack([-values, values])
    prediction = model.classes_[np.argmax(values, axis=1)]
    return prediction, -np.max(values, axis=1)


def main() -> None:
    started = time.time()
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    labels = np.load(protocol["data"]["labels"])
    splits = np.load(protocol["data"]["split"])
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol["formal"]["support_orders"].items()
    }
    indices, features = load_features()
    row_map = {int(index): row for row, index in enumerate(indices)}
    closed_rows, open_rows = [], []
    for seed in SEEDS:
        for shot in SHOTS:
            support = [index for class_id in range(6) for index in orders[seed][class_id][:shot]]
            support_rows = [row_map[int(index)] for index in support]
            model = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="linear", class_weight="balanced", decision_function_shape="ovr"))
            model.fit(features[support_rows], labels[support])
            for split in ("validation", "test"):
                query = splits[split].astype(np.int64)
                query_rows = [row_map[int(index)] for index in query]
                truth = labels[query]
                prediction = model.predict(features[query_rows])
                closed_rows.append(
                    {
                        "split": split, "method": "Frozen-DINO-linear-SVM", "seed": seed, "shot": shot,
                        "accuracy": accuracy_score(truth, prediction),
                        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                        "macro_f1": f1_score(truth, prediction, labels=list(range(6)), average="macro", zero_division=0),
                    }
                )
            if shot == 16:
                for unknown in range(5):
                    known = [value for value in range(6) if value != unknown]
                    known_support = [index for class_id in known for index in orders[seed][class_id][:shot]]
                    known_rows = [row_map[int(index)] for index in known_support]
                    open_model = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="linear", class_weight="balanced", decision_function_shape="ovr"))
                    open_model.fit(features[known_rows], labels[known_support])
                    for split in ("validation", "test"):
                        query = splits[split].astype(np.int64)
                        query_rows = [row_map[int(index)] for index in query]
                        truth = labels[query]
                        prediction, score = decision(open_model, features[query_rows])
                        unknown_mask = truth == unknown
                        known_mask = ~unknown_mask
                        binary = unknown_mask.astype(int)
                        open_rows.append(
                            {
                                "split": split, "method": "Frozen-DINO-linear-SVM", "seed": seed, "shot": shot,
                                "unknown_class": CLASS_NAMES[unknown], "auroc": roc_auc_score(binary, score),
                                "aupr": average_precision_score(binary, score), "fpr95": fpr95(binary, score),
                                "oscr": oscr(truth[known_mask], prediction[known_mask], score[known_mask], score[unknown_mask]),
                                "known_macro_f1": f1_score(truth[known_mask], prediction[known_mask], labels=known, average="macro", zero_division=0),
                            }
                        )
            print(f"DINO-SVM seed={seed} K={shot}", flush=True)

    closed = pd.DataFrame(closed_rows)
    opened = pd.DataFrame(open_rows)
    closed.to_csv(OUT / "dino_svm_closed_raw.csv", index=False)
    opened.to_csv(OUT / "dino_svm_open_raw.csv", index=False)
    closed.groupby(["split", "method", "shot"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"), balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    ).reset_index().to_csv(OUT / "dino_svm_closed_summary.csv", index=False)
    open_seed = opened.groupby(["split", "method", "shot", "seed"]).agg(
        auroc=("auroc", "mean"), aupr=("aupr", "mean"), fpr95=("fpr95", "mean"),
        oscr=("oscr", "mean"), known_macro_f1=("known_macro_f1", "mean"),
    ).reset_index()
    open_seed.groupby(["split", "method", "shot"]).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"), aupr_mean=("aupr", "mean"), aupr_sd=("aupr", "std"),
        fpr95_mean=("fpr95", "mean"), fpr95_sd=("fpr95", "std"), oscr_mean=("oscr", "mean"), oscr_sd=("oscr", "std"),
        known_macro_f1_mean=("known_macro_f1", "mean"), known_macro_f1_sd=("known_macro_f1", "std"),
    ).reset_index().to_csv(OUT / "dino_svm_open_summary.csv", index=False)
    receipt = {"status": "complete", "closed_rows": len(closed), "open_rows": len(opened), "elapsed_seconds": time.time() - started}
    (OUT / "dino_svm_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
