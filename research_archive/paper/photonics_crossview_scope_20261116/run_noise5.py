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
from run_noise_repeats import evaluate, extract_query, score_view  # noqa: E402


def main() -> None:
    started = time.time()
    snr = 5
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    protocol = common.load_protocol()
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol["formal"]["support_orders"].items()
    }
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    query_indices = np.load(common.SPLIT_PATH)["test"].astype(np.int64)
    labels = np.load(common.DATA_DIR / "labels.npy")[query_indices]
    model = common.screen.load_backbone(device)
    root = OUT / "noise_repeats"
    root.mkdir(exist_ok=True)
    closed_rows, open_rows = [], []
    for draw in range(5):
        view_scope = []
        rejection = None
        for representation in common.REPRESENTATIONS:
            query = extract_query(model, traces, query_indices, representation, snr, draw, device)
            scope, memory = score_view(query, representation, orders, device)
            view_scope.append(scope)
            if representation == "reshape64":
                rejection = memory
            del query, scope, memory
            torch.cuda.empty_cache()
        class_matrix = np.mean(np.stack(view_scope), axis=0)
        closed, opened = evaluate(class_matrix, rejection, labels, snr, draw)
        closed_rows.extend(closed)
        open_rows.extend(opened)
        pd.DataFrame(closed_rows).to_csv(root / "noise5_closed_raw.csv", index=False)
        pd.DataFrame(open_rows).to_csv(root / "noise5_open_raw.csv", index=False)
        print(f"SNR=5 draw={draw} complete", flush=True)
    receipt = {
        "status": "complete", "snr_db": 5, "draws": 5, "support_seeds": 5,
        "closed_rows": len(closed_rows), "open_rows": len(open_rows),
        "noise_sharing": "same trace-level draw across representations and support seeds",
        "elapsed_seconds": time.time() - started,
    }
    (root / "noise5_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
