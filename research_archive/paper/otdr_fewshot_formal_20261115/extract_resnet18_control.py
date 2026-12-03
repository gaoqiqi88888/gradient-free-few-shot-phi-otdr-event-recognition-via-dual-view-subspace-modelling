from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

import formal_common as common


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation", choices=common.REPRESENTATIONS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.time()
    protocol = common.load_protocol()
    splits = np.load(common.SPLIT_PATH)
    orders = protocol["formal"]["support_orders"]
    support = sorted(
        {
            int(index)
            for seed in orders.values()
            for values in seed.values()
            for index in values
        }
    )
    indices = np.unique(
        np.concatenate([np.asarray(support, dtype=np.int64), splits["test"]]).astype(np.int64)
    )
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval().to(device)
    model = torch.nn.Sequential(*list(backbone.children())[:-2]).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    outputs = []
    for start in range(0, len(indices), 64):
        batch_indices = indices[start : start + 64]
        images = common.screen.make_images(
            np.asarray(traces[batch_indices], dtype=np.float32),
            args.representation,
            168,
            device,
        )
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            feature_map = model(images)
            tokens = feature_map.flatten(2).transpose(1, 2)
            tokens = F.normalize(tokens.float(), dim=-1)
        outputs.append(tokens.cpu().half().numpy())
        print(
            f"resnet18 {args.representation} {min(start + 64, len(indices))}/{len(indices)}",
            flush=True,
        )
    matrix = np.concatenate(outputs)
    root = common.FEATURE_DIR / "stress"
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"resnet18_{args.representation}_indices.npy", indices)
    np.save(root / f"resnet18_{args.representation}_mid_f16.npy", matrix)
    receipt = {
        "status": "complete",
        "condition": "resnet18",
        "representation": args.representation,
        "backbone": "torchvision ResNet-18 ImageNet-1K V1",
        "frozen": True,
        "count": len(indices),
        "shape": list(matrix.shape),
        "elapsed_seconds": time.time() - started,
    }
    (root / f"resnet18_{args.representation}_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
