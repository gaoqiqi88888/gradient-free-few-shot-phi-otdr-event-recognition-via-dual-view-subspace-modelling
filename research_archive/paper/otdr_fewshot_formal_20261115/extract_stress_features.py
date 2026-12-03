from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import formal_common as common


CONDITIONS = [
    "shift", "blockperm", "noise20", "noise10", "noise0",
    "reshape32x128", "reshape128x32", "stft64", "stft256", "random_backbone",
]


def transform_traces(x: np.ndarray, indices: np.ndarray, condition: str) -> np.ndarray:
    output = np.asarray(x, dtype=np.float32).copy()
    if condition == "shift":
        for row, index in enumerate(indices):
            offset = int((int(index) * 2654435761 + 1013904223) % output.shape[1])
            output[row] = np.roll(output[row], offset)
    elif condition == "blockperm":
        reshaped = output.reshape(len(output), 16, -1)
        for row, index in enumerate(indices):
            permutation = np.random.default_rng(93000 + int(index)).permutation(16)
            reshaped[row] = reshaped[row, permutation]
        output = reshaped.reshape(output.shape)
    elif condition.startswith("noise"):
        snr = float(condition.removeprefix("noise"))
        centered = output - output.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(centered * centered, axis=1, keepdims=True)).clip(1e-6)
        for row, index in enumerate(indices):
            noise = np.random.default_rng(94000 + int(index) + int(snr) * 100).standard_normal(output.shape[1])
            noise = noise / np.sqrt(np.mean(noise * noise)).clip(1e-6)
            output[row] = output[row] + noise.astype(np.float32) * rms[row] / (10 ** (snr / 20))
    return output


def variant_images(x_np, representation, condition, device):
    if condition in {"shift", "blockperm", "noise20", "noise10", "noise0", "random_backbone"}:
        return common.screen.make_images(x_np, representation, 168, device)
    x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(device)
    x = common.screen.normalize_traces(x)
    if condition == "reshape32x128":
        image = x.reshape(-1, 32, 128)
    elif condition == "reshape128x32":
        image = x.reshape(-1, 128, 32)
    elif condition in {"stft64", "stft256"}:
        n_fft = int(condition.removeprefix("stft"))
        hop = n_fft // 4
        window = torch.hann_window(n_fft, device=device)
        image = torch.log1p(
            torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window,
                       center=True, return_complex=True).abs()
        )
    else:
        raise ValueError(condition)
    image = F.interpolate(image.unsqueeze(1), size=(168, 168), mode="bilinear", align_corners=False)
    image = common.screen.standardize_images(image[:, 0]).unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (image - mean) / std


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--representation", choices=common.REPRESENTATIONS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.condition.startswith("reshape") and args.representation != "reshape64":
        raise ValueError("reshape variants require --representation reshape64")
    if args.condition.startswith("stft") and args.representation != "log_stft":
        raise ValueError("STFT variants require --representation log_stft")
    started = time.time()
    protocol = common.load_protocol()
    labels = np.load(common.DATA_DIR / "labels.npy")
    splits = np.load(common.SPLIT_PATH)
    orders = protocol["formal"]["support_orders"]
    support = sorted({int(index) for seed in orders.values() for values in seed.values() for index in values})
    query_only = args.condition in {"shift", "blockperm", "noise20", "noise10", "noise0"}
    indices = splits["test"].astype(np.int64) if query_only else np.unique(
        np.concatenate([np.asarray(support, dtype=np.int64), splits["test"]]).astype(np.int64)
    )
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.condition == "random_backbone":
        model = common.screen.timm.create_model(
            "vit_small_patch14_dinov2", pretrained=False, num_classes=0, dynamic_img_size=True
        ).eval().to(device)
        torch.manual_seed(95000)
        for module in model.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
    else:
        model = common.screen.load_backbone(device)
    outputs = []
    for start in range(0, len(indices), 24):
        batch_indices = indices[start : start + 24]
        batch = np.asarray(traces[batch_indices], dtype=np.float32)
        batch = transform_traces(batch, batch_indices, args.condition)
        images = variant_images(batch, args.representation, args.condition, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            layers = model.get_intermediate_layers(images, n=[8, 9, 10, 11])
            mid = torch.stack(layers).mean(dim=0)
            mid = F.normalize(mid.float(), dim=-1)
        outputs.append(mid.cpu().half().numpy())
        print(f"{args.condition} {args.representation} {min(start + 24, len(indices))}/{len(indices)}", flush=True)
    matrix = np.concatenate(outputs)
    root = common.FEATURE_DIR / "stress"
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{args.condition}_{args.representation}_indices.npy", indices)
    np.save(root / f"{args.condition}_{args.representation}_mid_f16.npy", matrix)
    receipt = {
        "status": "complete", "condition": args.condition, "representation": args.representation,
        "query_only": query_only, "count": len(indices), "shape": list(matrix.shape),
        "elapsed_seconds": time.time() - started,
    }
    (root / f"{args.condition}_{args.representation}_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
