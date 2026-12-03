from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


ROOT = Path(r"C:\Users\rong")
SOURCE = ROOT / "paper" / "otdr_fewshot_formal_20261115"
SCREEN = ROOT / "paper" / "otdr_fewshot_screen_20261115"
OUT = ROOT / "paper" / "photonics_crossview_scope_20261116"
sys.path.insert(0, str(SOURCE))
import formal_common as common  # noqa: E402

VIEWS = ["log_stft", "reshape64", "cwt"]
VARIANCE = [0.90, 0.95, 0.99]
RANK_CAPS = [16, 32, 64]
SEEDS = [0, 1, 2, 3, 4]


def support_bank(view: str) -> tuple[np.ndarray, np.ndarray]:
    old_indices = np.load(SOURCE / "features" / f"{view}_indices.npy")
    old = np.load(SOURCE / "features" / f"{view}_mid_f16.npy", mmap_mode="r")
    new_indices = np.load(OUT / "missing_support_indices.npy")
    new = np.load(OUT / "features" / f"{view}_missing_mid_f16.npy", mmap_mode="r")
    return np.concatenate([old_indices, new_indices]), np.concatenate([np.asarray(old), np.asarray(new)], axis=0)


def main() -> None:
    started = time.time()
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol["formal"]["support_orders"].items()
    }
    labels_all = np.load(protocol["data"]["labels"])
    validation = np.load(protocol["data"]["split"])["validation"].astype(np.int64)
    truth = labels_all[validation]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = []
    for variance in VARIANCE:
        for rank_cap in RANK_CAPS:
            by_view = []
            for view_pos, view in enumerate(VIEWS):
                indices, bank = support_bank(view)
                row_map = {int(index): row for row, index in enumerate(indices)}
                old_indices = np.load(SOURCE / "features" / f"{view}_indices.npy")
                old_map = {int(index): row for row, index in enumerate(old_indices)}
                old = np.load(SOURCE / "features" / f"{view}_mid_f16.npy", mmap_mode="r")
                query = torch.from_numpy(np.asarray(old[[old_map[int(index)] for index in validation]], dtype=np.float32)).to(device)
                matrix = np.empty((len(SEEDS), len(validation), 6), dtype=np.float32)
                for seed_pos, seed in enumerate(SEEDS):
                    for class_id in range(6):
                        ids = orders[seed][class_id][:16]
                        support = torch.from_numpy(np.asarray(bank[[row_map[int(index)] for index in ids]], dtype=np.float32)).to(device)
                        support = support.reshape(-1, support.shape[-1])
                        torch.manual_seed(
                            71000 + view_pos * 10000 + seed * 1000 + int(round(variance * 100)) * 10 + rank_cap + class_id
                        )
                        pca = common.screen.fit_pca(support, variance, rank_cap)
                        matrix[seed_pos, :, class_id] = common.class_scores(query, support, pca)["scope_mean"]
                by_view.append(matrix)
                del query, bank, matrix
                torch.cuda.empty_cache()
            fused = np.mean(np.stack(by_view), axis=0)
            for seed_pos, seed in enumerate(SEEDS):
                prediction = fused[seed_pos].argmin(axis=1)
                rows.append(
                    {
                        "pca_variance": variance, "rank_cap": rank_cap, "token_aggregation": "mean",
                        "seed": seed, "shot": 16, "accuracy": accuracy_score(truth, prediction),
                        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                        "macro_f1": f1_score(truth, prediction, labels=list(range(6)), average="macro", zero_division=0),
                    }
                )
            print(f"variance={variance} rank={rank_cap}", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "scope_sensitivity_raw.csv", index=False)
    raw.groupby(["pca_variance", "rank_cap", "token_aggregation", "shot"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"), balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    ).reset_index().to_csv(OUT / "scope_sensitivity_summary.csv", index=False)

    screen = pd.read_csv(SCREEN / "crossview_closed_summary.csv")
    selected = screen[
        (screen["views"] == "log_stft+reshape64+cwt")
        & (screen["method"] == "crossview_scope_max_mean")
        & (screen["shot"] == 16)
    ][["aggregator", "shot", "accuracy_mean", "balanced_accuracy_mean", "macro_f1_mean", "macro_f1_sd"]]
    selected.to_csv(OUT / "token_aggregation_screen_summary.csv", index=False)
    receipt = {
        "status": "complete", "split": "validation", "support_seeds": SEEDS, "shot": 16,
        "variance_values": VARIANCE, "rank_caps": RANK_CAPS,
        "aggregation_source": "original balanced validation screening subset",
        "elapsed_seconds": time.time() - started,
    }
    (OUT / "scope_sensitivity_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
