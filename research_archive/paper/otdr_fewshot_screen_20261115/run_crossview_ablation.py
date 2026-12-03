from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_screen as screen


ROOT = Path(r"C:\Users\rong\paper\otdr_fewshot_screen_20261115")
VIEW_SETS = [
    ("log_stft", "reshape64"),
    ("log_stft", "cwt"),
    ("reshape64", "cwt"),
    ("log_stft", "reshape64", "cwt"),
]
BASE_METHODS = ["calibrated_sum", "scope_max"]
AGGREGATORS = ["mean", "tvar10"]
FUSIONS = ["mean", "max", "geomean"]


def compute_view_scores(mid, indices, query_indices, support_orders, args, device):
    index_to_row = {int(idx): row for row, idx in enumerate(indices)}
    q_rows = [index_to_row[int(i)] for i in query_indices]
    query = torch.from_numpy(mid[q_rows].astype(np.float32)).to(device)
    n_query, n_tokens, dim = query.shape
    query_flat = query.reshape(-1, dim)
    result = {}
    for seed in screen.SEEDS:
        for shot in screen.SHOTS:
            matrices = {
                method: {agg: np.zeros((n_query, 6), dtype=np.float32) for agg in AGGREGATORS}
                for method in BASE_METHODS
            }
            for c in range(6):
                support_ids = support_orders[seed][c][:shot]
                rows = [index_to_row[int(i)] for i in support_ids]
                support = torch.from_numpy(mid[rows].astype(np.float32)).to(device).reshape(-1, dim)
                pca = screen.fit_pca(support, args.pca_variance, args.pca_rank_cap)
                scores = screen.token_scores(query_flat, support, pca)
                for method in BASE_METHODS:
                    values = scores[method].reshape(n_query, n_tokens)
                    for agg in AGGREGATORS:
                        matrices[method][agg][:, c] = screen.aggregate(values, agg).cpu().numpy()
            result[(seed, shot)] = matrices
            print(f"view scores seed={seed} shot={shot}", flush=True)
    return result


def fuse(stack: np.ndarray, operation: str):
    if operation == "mean":
        return stack.mean(axis=0)
    if operation == "max":
        return stack.max(axis=0)
    if operation == "geomean":
        return np.exp(np.log(np.maximum(stack, 1e-12)).mean(axis=0))
    raise ValueError(operation)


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
    view_scores = {}
    for representation in screen.REPRESENTATIONS:
        data = np.load(ROOT / "features" / f"{representation}_dino_vits14_screen.npz")
        view_scores[representation] = compute_view_scores(
            data["mid"], data["indices"], query_indices, support_orders, args, device
        )

    closed_rows, open_rows = [], []
    for seed, shot in itertools.product(screen.SEEDS, screen.SHOTS):
        for views in VIEW_SETS:
            view_name = "+".join(views)
            for base_method, aggregator, fusion in itertools.product(BASE_METHODS, AGGREGATORS, FUSIONS):
                stack = np.stack([
                    view_scores[view][(seed, shot)][base_method][aggregator]
                    for view in views
                ])
                matrix = fuse(stack, fusion)
                method = f"crossview_{base_method}_{fusion}"
                closed, _, _ = screen.evaluate_score_matrix(matrix, query_labels, list(range(6)))
                closed_rows.append({
                    "views": view_name, "method": method, "aggregator": aggregator,
                    "seed": seed, "shot": shot, **closed,
                })
                for unknown in screen.EVENT_LABELS:
                    known = [c for c in range(6) if c != unknown]
                    _, pred, minimum = screen.evaluate_score_matrix(matrix, query_labels, known)
                    is_unknown = query_labels == unknown
                    known_mask = ~is_unknown
                    y_binary = is_unknown.astype(int)
                    open_rows.append({
                        "views": view_name, "method": method, "aggregator": aggregator,
                        "seed": seed, "shot": shot, "unknown_class": screen.CLASS_NAMES[unknown],
                        "auroc": screen.roc_auc_score(y_binary, minimum),
                        "aupr": screen.average_precision_score(y_binary, minimum),
                        "fpr95": screen.fpr_at_95_tpr(y_binary, minimum),
                        "oscr": screen.oscr_score(
                            query_labels[known_mask], pred[known_mask], minimum[known_mask], minimum[is_unknown]
                        ),
                        "known_macro_f1": screen.f1_score(
                            query_labels[known_mask], pred[known_mask], labels=known,
                            average="macro", zero_division=0,
                        ),
                    })

    closed_df = pd.DataFrame(closed_rows)
    open_df = pd.DataFrame(open_rows)
    keys = ["views", "method", "aggregator", "shot"]
    closed_summary = closed_df.groupby(keys).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std")
    ).reset_index()
    open_seed = open_df.groupby(keys + ["seed"]).agg(
        auroc=("auroc", "mean"), aupr=("aupr", "mean"), fpr95=("fpr95", "mean"),
        oscr=("oscr", "mean"), known_macro_f1=("known_macro_f1", "mean")
    ).reset_index()
    open_summary = open_seed.groupby(keys).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        aupr_mean=("aupr", "mean"), fpr95_mean=("fpr95", "mean"),
        oscr_mean=("oscr", "mean"), oscr_sd=("oscr", "std"),
        known_macro_f1_mean=("known_macro_f1", "mean")
    ).reset_index()
    by_unknown = open_df.groupby(keys + ["unknown_class"]).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        aupr_mean=("aupr", "mean"), fpr95_mean=("fpr95", "mean"),
        oscr_mean=("oscr", "mean"), known_macro_f1_mean=("known_macro_f1", "mean")
    ).reset_index()
    closed_df.to_csv(ROOT / "crossview_closed_raw.csv", index=False)
    open_df.to_csv(ROOT / "crossview_open_raw.csv", index=False)
    closed_summary.to_csv(ROOT / "crossview_closed_summary.csv", index=False)
    open_summary.to_csv(ROOT / "crossview_open_summary.csv", index=False)
    by_unknown.to_csv(ROOT / "crossview_open_by_unknown.csv", index=False)
    receipt = {
        "status": "complete", "closed_rows": len(closed_df), "open_rows": len(open_df),
        "view_sets": [list(v) for v in VIEW_SETS], "base_methods": BASE_METHODS,
        "aggregators": AGGREGATORS, "fusions": FUSIONS,
    }
    (ROOT / "crossview_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
