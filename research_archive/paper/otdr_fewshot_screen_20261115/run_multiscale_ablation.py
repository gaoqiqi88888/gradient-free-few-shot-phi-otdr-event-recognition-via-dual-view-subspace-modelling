from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_screen as screen


ROOT = Path(r"C:\Users\rong\paper\otdr_fewshot_screen_20261115")


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    args = screen.parse_args()
    labels = np.load(screen.DATA_DIR / "labels.npy")
    query_indices = np.asarray(protocol["selected"]["query_indices"], dtype=np.int64)
    query_labels = labels[query_indices]
    support_orders = {
        int(seed): {int(c): ids for c, ids in by_class.items()}
        for seed, by_class in protocol["selected"]["support_orders"].items()
    }
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    all_closed, all_open = [], []
    keep = {
        "subspace_pca": "multiscale_subspace_pca",
        "memory_knn": "multiscale_memory_knn",
        "raw_sum": "multiscale_raw_sum",
        "calibrated_sum": "multiscale_calibrated_sum",
        "calibrated_geomean": "multiscale_calibrated_geomean",
        "scope_max": "multiscale_scope_max",
    }
    for representation in screen.REPRESENTATIONS:
        data = np.load(ROOT / "features" / f"{representation}_dino_vits14_screen.npz")
        indices = data["indices"]
        multi = data["multi"]
        closed, opened = screen.run_configuration(
            multi, multi, indices, query_indices, query_labels, support_orders,
            representation, args, device,
        )
        closed = [row for row in closed if row["method"] in keep]
        opened = [row for row in opened if row["method"] in keep]
        for row in closed + opened:
            row["method"] = keep[row["method"]]
        all_closed.extend(closed)
        all_open.extend(opened)

    closed_df = pd.DataFrame(all_closed)
    open_df = pd.DataFrame(all_open)
    closed_summary, open_summary = screen.summarize(closed_df, open_df)
    closed_df.to_csv(ROOT / "multiscale_closed_raw.csv", index=False)
    open_df.to_csv(ROOT / "multiscale_open_raw.csv", index=False)
    closed_summary.to_csv(ROOT / "multiscale_closed_summary.csv", index=False)
    open_summary.to_csv(ROOT / "multiscale_open_summary.csv", index=False)
    by_unknown = open_df.groupby(
        ["representation", "method", "aggregator", "shot", "unknown_class"]
    ).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        aupr_mean=("aupr", "mean"), fpr95_mean=("fpr95", "mean"),
        oscr_mean=("oscr", "mean"), known_macro_f1_mean=("known_macro_f1", "mean")
    ).reset_index()
    by_unknown.to_csv(ROOT / "multiscale_open_by_unknown.csv", index=False)
    receipt = {
        "status": "complete",
        "closed_rows": len(closed_df),
        "open_rows": len(open_df),
        "source_features": "cached full+pooled DINOv2-S tokens from the primary screen",
    }
    (ROOT / "multiscale_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
