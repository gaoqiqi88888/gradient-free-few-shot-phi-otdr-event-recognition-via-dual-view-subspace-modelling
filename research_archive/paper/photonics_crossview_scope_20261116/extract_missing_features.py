from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(r"C:\Users\rong")
SOURCE = ROOT / "paper" / "otdr_fewshot_formal_20261115"
SCREEN = ROOT / "paper" / "otdr_fewshot_screen_20261115"
OUT = ROOT / "paper" / "photonics_crossview_scope_20261116"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SCREEN))
import formal_common as common  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation", choices=common.REPRESENTATIONS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.time()
    indices = np.load(OUT / "missing_support_indices.npy")
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = common.screen.load_backbone(device)
    mid, _ = common.screen.extract_features(
        traces, indices, args.representation, model, common.screen_args(str(device)), device
    )
    np.save(OUT / "features" / f"{args.representation}_missing_mid_f16.npy", mid.astype(np.float16))
    receipt = {
        "representation": args.representation,
        "indices": len(indices),
        "shape": list(mid.shape),
        "device": str(device),
        "elapsed_seconds": time.time() - started,
    }
    (OUT / "features" / f"{args.representation}_missing_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
