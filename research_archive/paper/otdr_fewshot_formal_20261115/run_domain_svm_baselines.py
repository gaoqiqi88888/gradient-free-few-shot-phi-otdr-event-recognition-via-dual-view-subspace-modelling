from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import formal_common as common


def handcrafted_35(traces: np.ndarray, batch_size: int = 512) -> np.ndarray:
    parts = []
    for start in range(0, len(traces), batch_size):
        x = np.asarray(traces[start : start + batch_size], dtype=np.float32)
        x = x - x.mean(axis=1, keepdims=True)
        x = x / np.sqrt(np.mean(x * x, axis=1, keepdims=True)).clip(1e-6)
        image = x.reshape(-1, 64, 64)
        q25, q50, q75 = np.percentile(x, [25, 50, 75], axis=1)
        intensity = np.column_stack(
            [x.mean(1), x.std(1), x.min(1), x.max(1), q25, q50, q75, np.sqrt(np.mean(x * x, axis=1))]
        )
        gx = np.diff(image, axis=2)
        gy = np.diff(image, axis=1)
        gradient = np.column_stack(
            [np.abs(gx).mean((1, 2)), gx.std((1, 2)), np.abs(gx).max((1, 2)),
             np.abs(gy).mean((1, 2)), gy.std((1, 2)), np.abs(gy).max((1, 2))]
        )
        lap = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
        curvature = np.column_stack([np.abs(lap).mean(1), lap.std(1), np.abs(lap).max(1)])
        power = np.abs(np.fft.rfft(x, axis=1))[:, 1:] ** 2
        probability = power / power.sum(axis=1, keepdims=True).clip(1e-12)
        frequency = np.arange(1, power.shape[1] + 1, dtype=np.float32) / (2 * power.shape[1])
        centroid = (probability * frequency).sum(1)
        spread = np.sqrt((probability * (frequency[None] - centroid[:, None]) ** 2).sum(1))
        entropy = -(probability * np.log(probability.clip(1e-12))).sum(1) / np.log(power.shape[1])
        flatness = np.exp(np.log(power.clip(1e-12)).mean(1)) / power.mean(1).clip(1e-12)
        cumulative = np.cumsum(probability, axis=1)
        rolloff = np.argmax(cumulative >= 0.85, axis=1) / power.shape[1]
        peak = np.argmax(power, axis=1) / power.shape[1]
        bands = np.stack([chunk.sum(1) for chunk in np.array_split(probability, 8, axis=1)], axis=1)
        spectral = np.column_stack([centroid, spread, entropy, flatness, rolloff, peak, bands])
        high = image > 1.0
        low = image < -1.0
        morphology = np.column_stack(
            [high.mean((1, 2)), low.mean((1, 2)), np.not_equal(high[:, :, 1:], high[:, :, :-1]).mean((1, 2)),
             np.not_equal(high[:, 1:, :], high[:, :-1, :]).mean((1, 2))]
        )
        result = np.column_stack([intensity, gradient, curvature, spectral, morphology]).astype(np.float32)
        assert result.shape[1] == 35
        parts.append(result)
    return np.concatenate(parts)


def decision_scores(model, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    decision = model.decision_function(features)
    if decision.ndim == 1:
        decision = np.column_stack([-decision, decision])
    prediction = model.classes_[np.argmax(decision, axis=1)]
    unknown_score = -np.max(decision, axis=1)
    return prediction, unknown_score


def evaluate_open(labels, prediction, score, unknown, known_classes):
    unknown_mask = labels == unknown
    known_mask = ~unknown_mask
    binary = unknown_mask.astype(int)
    return {
        "unknown_class": common.CLASS_NAMES[unknown],
        "auroc": roc_auc_score(binary, score),
        "aupr": average_precision_score(binary, score),
        "fpr95": common.screen.fpr_at_95_tpr(binary, score),
        "oscr": common.screen.oscr_score(
            labels[known_mask], prediction[known_mask], score[known_mask], score[unknown_mask]
        ),
        "known_macro_f1": f1_score(
            labels[known_mask], prediction[known_mask], labels=known_classes, average="macro", zero_division=0
        ),
    }


def main() -> None:
    started = time.time()
    protocol = common.load_protocol()
    labels = np.load(common.DATA_DIR / "labels.npy")
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    splits = np.load(common.SPLIT_PATH)
    feature_indices = np.asarray(protocol["formal"]["feature_indices"], dtype=np.int64)
    index_to_row = {int(index): row for row, index in enumerate(feature_indices)}
    handcrafted_path = common.FEATURE_DIR / "handcrafted35.npy"
    if handcrafted_path.exists():
        handcrafted = np.load(handcrafted_path, mmap_mode="r")
    else:
        handcrafted = handcrafted_35(traces[feature_indices])
        np.save(handcrafted_path, handcrafted)
    alexnet_features = np.load(common.FEATURE_DIR / "alexnet_fc7_f16.npy", mmap_mode="r")
    feature_sets = {
        "Yang2023-inspired-WSVM": (handcrafted, {"C": 10.0, "kernel": "rbf"}),
        "AlexNet-transfer-SVM": (alexnet_features, {"C": 1.0, "kernel": "linear"}),
    }
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol["formal"]["support_orders"].items()
    }
    closed_rows, open_rows = [], []
    for method, (features, svm_args) in feature_sets.items():
        for seed in common.SEEDS:
            for shot in common.SHOTS:
                support_ids = [index for class_id in range(6) for index in orders[seed][class_id][:shot]]
                support_rows = [index_to_row[int(index)] for index in support_ids]
                support_labels = labels[support_ids]
                closed_model = make_pipeline(
                    StandardScaler(), SVC(class_weight="balanced", decision_function_shape="ovr", **svm_args)
                )
                closed_model.fit(np.asarray(features[support_rows], dtype=np.float32), support_labels)
                for split in ("validation", "test"):
                    query_indices = splits[split]
                    query_rows = [index_to_row[int(index)] for index in query_indices]
                    query_features = np.asarray(features[query_rows], dtype=np.float32)
                    query_labels = labels[query_indices]
                    prediction = closed_model.predict(query_features)
                    closed_rows.append(
                        {
                            "split": split, "method": method, "seed": seed, "shot": shot,
                            "accuracy": accuracy_score(query_labels, prediction),
                            "balanced_accuracy": balanced_accuracy_score(query_labels, prediction),
                            "macro_f1": f1_score(query_labels, prediction, labels=list(range(6)), average="macro", zero_division=0),
                        }
                    )
                for unknown in common.EVENT_LABELS:
                    known = [class_id for class_id in range(6) if class_id != unknown]
                    known_support = [index for class_id in known for index in orders[seed][class_id][:shot]]
                    known_rows = [index_to_row[int(index)] for index in known_support]
                    model = make_pipeline(
                        StandardScaler(), SVC(class_weight="balanced", decision_function_shape="ovr", **svm_args)
                    )
                    model.fit(np.asarray(features[known_rows], dtype=np.float32), labels[known_support])
                    for split in ("validation", "test"):
                        query_indices = splits[split]
                        query_rows = [index_to_row[int(index)] for index in query_indices]
                        query_features = np.asarray(features[query_rows], dtype=np.float32)
                        query_labels = labels[query_indices]
                        prediction, score = decision_scores(model, query_features)
                        open_rows.append(
                            {"split": split, "method": method, "seed": seed, "shot": shot,
                             **evaluate_open(query_labels, prediction, score, unknown, known)}
                        )
                print(f"{method} seed={seed} shot={shot}", flush=True)
    closed = pd.DataFrame(closed_rows)
    opened = pd.DataFrame(open_rows)
    closed.to_csv(common.FORMAL_DIR / "domain_svm_closed_raw.csv", index=False)
    opened.to_csv(common.FORMAL_DIR / "domain_svm_open_raw.csv", index=False)
    closed.groupby(["split", "method", "shot"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    ).reset_index().to_csv(common.FORMAL_DIR / "domain_svm_closed_summary.csv", index=False)
    seed_open = opened.groupby(["split", "method", "shot", "seed"]).agg(
        auroc=("auroc", "mean"), aupr=("aupr", "mean"), fpr95=("fpr95", "mean"),
        oscr=("oscr", "mean"), known_macro_f1=("known_macro_f1", "mean"),
    ).reset_index()
    seed_open.groupby(["split", "method", "shot"]).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        aupr_mean=("aupr", "mean"), fpr95_mean=("fpr95", "mean"),
        oscr_mean=("oscr", "mean"), oscr_sd=("oscr", "std"),
        known_macro_f1_mean=("known_macro_f1", "mean"),
    ).reset_index().to_csv(common.FORMAL_DIR / "domain_svm_open_summary.csv", index=False)
    receipt = {
        "status": "complete", "closed_rows": len(closed), "open_rows": len(opened),
        "reproduction_boundary": "dataset-local adaptations, not exact source-paper reproductions",
        "elapsed_seconds": time.time() - started,
    }
    (common.FORMAL_DIR / "domain_svm_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
