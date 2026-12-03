from __future__ import annotations

import json
import time

import numpy as np
import torch
from torchvision.models import AlexNet_Weights, alexnet

import formal_common as common


@torch.inference_mode()
def main() -> None:
    started = time.time()
    protocol = common.load_protocol()
    indices = np.asarray(protocol["formal"]["feature_indices"], dtype=np.int64)
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).eval().to(device)
    outputs = []
    for start in range(0, len(indices), 64):
        batch_indices = indices[start : start + 64]
        images = common.screen.make_images(traces[batch_indices], "log_stft", 224, device)
        features = model.features(images)
        features = model.avgpool(features)
        features = torch.flatten(features, 1)
        for layer in list(model.classifier)[:6]:
            features = layer(features)
        features = torch.nn.functional.normalize(features.float(), dim=1)
        outputs.append(features.cpu().half().numpy())
        print(f"alexnet features {min(start + 64, len(indices))}/{len(indices)}", flush=True)
    matrix = np.concatenate(outputs)
    np.save(common.FEATURE_DIR / "alexnet_indices.npy", indices)
    np.save(common.FEATURE_DIR / "alexnet_fc7_f16.npy", matrix)
    receipt = {
        "status": "complete",
        "backbone": "torchvision AlexNet ImageNet-1K V1",
        "frozen": True,
        "representation": "log-STFT",
        "shape": list(matrix.shape),
        "elapsed_seconds": time.time() - started,
    }
    (common.FEATURE_DIR / "alexnet_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
