from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score


ROOT = Path(r"C:\Users\rong")
SOURCE = ROOT / "paper" / "otdr_fewshot_formal_20261115"
OUT = ROOT / "paper" / "photonics_crossview_scope_20261116"
sys.path.insert(0, str(SOURCE))
import formal_common as common  # noqa: E402

VIEWS = ["log_stft", "reshape64", "cwt"]
SHOTS = [1, 2, 4, 8, 16]
SEEDS = list(range(20))


def load_support_bank(view: str) -> tuple[np.ndarray, np.ndarray]:
    old_indices = np.load(SOURCE / "features" / f"{view}_indices.npy")
    old_features = np.load(SOURCE / "features" / f"{view}_mid_f16.npy", mmap_mode="r")
    new_indices = np.load(OUT / "missing_support_indices.npy")
    new_features = np.load(OUT / "features" / f"{view}_missing_mid_f16.npy", mmap_mode="r")
    indices = np.concatenate([old_indices, new_indices])
    features = np.concatenate([np.asarray(old_features), np.asarray(new_features)], axis=0)
    return indices, features


def evaluate_closed(matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    prediction = matrix.argmin(axis=1)
    return {
        "accuracy": accuracy_score(labels, prediction),
        "balanced_accuracy": balanced_accuracy_score(labels, prediction),
        "macro_f1": f1_score(labels, prediction, labels=list(range(6)), average="macro", zero_division=0),
    }


def evaluate_open(class_matrix: np.ndarray, rejection: np.ndarray, labels: np.ndarray) -> list[dict]:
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
                "fpr95": common.screen.fpr_at_95_tpr(binary, score),
                "oscr": common.screen.oscr_score(
                    labels[known_mask], prediction[known_mask], score[known_mask], score[unknown_mask]
                ),
                "known_macro_f1": f1_score(
                    labels[known_mask], prediction[known_mask], labels=known, average="macro", zero_division=0
                ),
            }
        )
    return rows


def main() -> None:
    started = time.time()
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol["formal"]["support_orders"].items()
    }
    labels_all = np.load(protocol["data"]["labels"])
    splits = np.load(protocol["data"]["split"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = common.screen_args(str(device))
    score_dir = OUT / "scores"
    score_dir.mkdir(exist_ok=True)

    for split in ("validation", "test"):
        query_indices = splits[split].astype(np.int64)
        for view_pos, view in enumerate(VIEWS):
            bank_indices, bank = load_support_bank(view)
            row_map = {int(index): row for row, index in enumerate(bank_indices)}
            old_indices = np.load(SOURCE / "features" / f"{view}_indices.npy")
            old_map = {int(index): row for row, index in enumerate(old_indices)}
            old_features = np.load(SOURCE / "features" / f"{view}_mid_f16.npy", mmap_mode="r")
            query_rows = [old_map[int(index)] for index in query_indices]
            query = torch.from_numpy(np.asarray(old_features[query_rows], dtype=np.float32)).to(device)
            shape = (len(SEEDS), len(SHOTS), len(query_indices), 6)
            scope = np.empty(shape, dtype=np.float32)
            memory = np.empty(shape, dtype=np.float32)
            pca_tail = np.empty(shape, dtype=np.float32)
            calibrated_sum = np.empty(shape, dtype=np.float32)
            for seed_pos, seed in enumerate(SEEDS):
                for shot_pos, shot in enumerate(SHOTS):
                    for class_id in range(6):
                        support_ids = orders[seed][class_id][:shot]
                        support_rows = [row_map[int(index)] for index in support_ids]
                        support = torch.from_numpy(np.asarray(bank[support_rows], dtype=np.float32)).to(device)
                        support = support.reshape(-1, support.shape[-1])
                        torch.manual_seed(61000 + view_pos * 10000 + seed * 100 + shot_pos * 10 + class_id)
                        pca = common.screen.fit_pca(support, cfg.pca_variance, cfg.pca_rank_cap)
                        scores = common.class_scores(query, support, pca)
                        scope[seed_pos, shot_pos, :, class_id] = scores["scope_mean"]
                        memory[seed_pos, shot_pos, :, class_id] = scores["memory_mean"]
                        pca_tail[seed_pos, shot_pos, :, class_id] = scores["pca_tvar01"]
                        calibrated_sum[seed_pos, shot_pos, :, class_id] = scores["calibrated_sum_mean"]
                    print(f"{split} {view} seed={seed} K={shot}", flush=True)
            np.savez_compressed(
                score_dir / f"{split}_{view}_scores20.npz",
                query_indices=query_indices,
                query_labels=labels_all[query_indices],
                seeds=np.asarray(SEEDS),
                shots=np.asarray(SHOTS),
                scope_mean=scope,
                memory_mean=memory,
                pca_tvar01=pca_tail,
                calibrated_sum_mean=calibrated_sum,
            )
            del query, scope, memory, pca_tail, calibrated_sum, bank
            torch.cuda.empty_cache()

    closed_rows, open_rows = [], []
    for split in ("validation", "test"):
        payload = {view: np.load(score_dir / f"{split}_{view}_scores20.npz") for view in VIEWS}
        labels = payload["reshape64"]["query_labels"]
        matrices = {
            "CrossView-SCOPE": np.mean(np.stack([payload[view]["scope_mean"] for view in VIEWS]), axis=0),
            "SubspaceAD-style": payload["reshape64"]["pca_tvar01"],
            "Memory-kNN": payload["reshape64"]["memory_mean"],
            "Calibrated-sum": payload["reshape64"]["calibrated_sum_mean"],
        }
        rejection = payload["reshape64"]["memory_mean"]
        for method, cube in matrices.items():
            for seed_pos, seed in enumerate(SEEDS):
                for shot_pos, shot in enumerate(SHOTS):
                    closed_rows.append(
                        {"split": split, "method": method, "seed": seed, "shot": shot, **evaluate_closed(cube[seed_pos, shot_pos], labels)}
                    )
                    use_rejection = rejection[seed_pos, shot_pos] if method == "CrossView-SCOPE" else cube[seed_pos, shot_pos]
                    open_method = "CrossView-SCOPE-Decoupled" if method == "CrossView-SCOPE" else method
                    for row in evaluate_open(cube[seed_pos, shot_pos], use_rejection, labels):
                        open_rows.append({"split": split, "method": open_method, "seed": seed, "shot": shot, **row})

    closed = pd.DataFrame(closed_rows)
    opened = pd.DataFrame(open_rows)
    closed.to_csv(OUT / "extended_closed_raw.csv", index=False)
    opened.to_csv(OUT / "extended_open_raw.csv", index=False)
    closed.groupby(["split", "method", "shot"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"), balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    ).reset_index().to_csv(OUT / "extended_closed_summary.csv", index=False)
    open_seed = opened.groupby(["split", "method", "shot", "seed"]).agg(
        auroc=("auroc", "mean"), aupr=("aupr", "mean"), fpr95=("fpr95", "mean"),
        oscr=("oscr", "mean"), known_macro_f1=("known_macro_f1", "mean"),
    ).reset_index()
    open_seed.groupby(["split", "method", "shot"]).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"), aupr_mean=("aupr", "mean"), aupr_sd=("aupr", "std"),
        fpr95_mean=("fpr95", "mean"), fpr95_sd=("fpr95", "std"), oscr_mean=("oscr", "mean"), oscr_sd=("oscr", "std"),
        known_macro_f1_mean=("known_macro_f1", "mean"), known_macro_f1_sd=("known_macro_f1", "std"),
    ).reset_index().to_csv(OUT / "extended_open_summary.csv", index=False)
    receipt = {
        "status": "complete",
        "support_seeds": len(SEEDS),
        "shots": SHOTS,
        "closed_rows": len(closed),
        "open_rows": len(opened),
        "elapsed_seconds": time.time() - started,
    }
    (OUT / "extended_scope_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
