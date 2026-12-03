from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(r"C:\Users\rong")
SOURCE = ROOT / "paper" / "otdr_fewshot_formal_20261115"
OUT = ROOT / "paper" / "photonics_crossview_scope_20261116"
sys.path.insert(0, str(SOURCE))
import formal_common as common  # noqa: E402
from run_noise_repeats import evaluate, extract_query  # noqa: E402


SNRS = [20, 10, 5, 0]
DRAWS = list(range(5))
SEEDS = list(range(5))
VIEWS = ["log_stft", "reshape64", "cwt"]


def fit_support_models(representation: str, orders: dict, device: torch.device):
    indices = np.load(common.feature_paths(representation)[0])
    features = np.load(common.feature_paths(representation)[1], mmap_mode="r")
    row_map = {int(index): row for row, index in enumerate(indices)}
    cfg = common.screen_args(str(device))
    view_pos = VIEWS.index(representation)
    models = []
    for seed in SEEDS:
        seed_models = []
        for class_id in range(6):
            support_ids = orders[seed][class_id][:16]
            rows = [row_map[int(index)] for index in support_ids]
            support = torch.from_numpy(np.asarray(features[rows], dtype=np.float32)).to(device)
            support = support.reshape(-1, support.shape[-1])
            pca_seed = 71000 + view_pos * 10000 + seed * 100 + class_id
            torch.manual_seed(pca_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(pca_seed)
            pca = common.screen.fit_pca(support, cfg.pca_variance, cfg.pca_rank_cap)
            seed_models.append((support, pca))
        models.append(seed_models)
    return models


def score_view(query_np: np.ndarray, models, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    query = torch.from_numpy(np.asarray(query_np, dtype=np.float32)).to(device)
    scope = np.zeros((len(SEEDS), len(query_np), 6), dtype=np.float32)
    memory = np.zeros_like(scope)
    for seed_pos, seed_models in enumerate(models):
        for class_id, (support, pca) in enumerate(seed_models):
            scores = common.class_scores(query, support, pca)
            scope[seed_pos, :, class_id] = scores["scope_mean"]
            memory[seed_pos, :, class_id] = scores["memory_mean"]
    return scope, memory


def main() -> None:
    started = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol["formal"]["support_orders"].items()
        if int(seed) in SEEDS
    }
    traces = np.load(protocol["data"]["traces"], mmap_mode="r")
    split = np.load(protocol["data"]["split"])
    query_indices = split["test"].astype(np.int64)
    labels_all = np.load(protocol["data"]["labels"])
    labels = labels_all[query_indices]
    model = common.screen.load_backbone(device)
    score_root = OUT / "noise_repeats" / "deterministic_scores"
    score_root.mkdir(parents=True, exist_ok=True)

    for view in VIEWS:
        support_models = fit_support_models(view, orders, device)
        for snr in SNRS:
            for draw in DRAWS:
                query = extract_query(model, traces, query_indices, view, snr, draw, device)
                scope, memory = score_view(query, support_models, device)
                np.savez_compressed(
                    score_root / f"{view}_snr{snr}_draw{draw}.npz",
                    query_indices=query_indices,
                    query_labels=labels,
                    scope_mean=scope,
                    memory_mean=memory,
                )
                del query, scope, memory
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"{view} SNR={snr} draw={draw} complete", flush=True)
        del support_models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    closed_rows, open_rows = [], []
    for snr in SNRS:
        for draw in DRAWS:
            payload = {
                view: np.load(score_root / f"{view}_snr{snr}_draw{draw}.npz")
                for view in VIEWS
            }
            class_matrix = np.mean(
                np.stack([payload[view]["scope_mean"] for view in VIEWS]), axis=0
            )
            rejection = payload["reshape64"]["memory_mean"]
            closed, opened = evaluate(class_matrix, rejection, labels, snr, draw)
            closed_rows.extend(closed)
            open_rows.extend(opened)

    root = OUT / "noise_repeats"
    pd.DataFrame(closed_rows).to_csv(root / "deterministic_noise_closed_raw.csv", index=False)
    pd.DataFrame(open_rows).to_csv(root / "deterministic_noise_open_raw.csv", index=False)
    receipt = {
        "status": "complete",
        "snr_db": SNRS,
        "draws_per_snr": len(DRAWS),
        "support_seeds": len(SEEDS),
        "closed_rows": len(closed_rows),
        "open_rows": len(open_rows),
        "pca_seed_rule": "71000 + view_position*10000 + support_seed*100 + class_id",
        "noise_sharing": "same trace-level draw across representations and support seeds",
        "elapsed_seconds": time.time() - started,
    }
    (root / "deterministic_noise_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
