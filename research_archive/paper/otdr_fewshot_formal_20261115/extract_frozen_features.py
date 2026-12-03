from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import formal_common as common


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation", choices=common.REPRESENTATIONS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.time()
    protocol = common.load_protocol()
    indices = np.asarray(protocol["formal"]["feature_indices"], dtype=np.int64)
    index_path, mid_path, multi_path = common.feature_paths(args.representation)
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = common.screen.load_backbone(device)
    mid, multi = common.screen.extract_features(
        traces,
        indices,
        args.representation,
        model,
        common.screen_args(str(device)),
        device,
    )
    np.save(index_path, indices)
    np.save(mid_path, mid.astype(np.float16))
    if args.representation == "reshape64":
        np.save(multi_path, multi.astype(np.float16))
    receipt = {
        "representation": args.representation,
        "indices": len(indices),
        "mid_shape": list(mid.shape),
        "multi_saved": args.representation == "reshape64",
        "device": str(device),
        "elapsed_seconds": time.time() - started,
    }
    (common.FEATURE_DIR / f"{args.representation}_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
