from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn

import formal_common as common
from run_fewshot_1dcnn import Small1DCNN, normalize, predict


def main() -> None:
    started = time.time()
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    labels = np.load(common.DATA_DIR / "labels.npy")
    splits = np.load(common.SPLIT_PATH)
    train = splits["train"]
    device = torch.device("cuda:0")
    rows = []
    for seed in (0, 1, 2):
        torch.manual_seed(81000 + seed)
        generator = np.random.default_rng(81000 + seed)
        by_class = {class_id: train[labels[train] == class_id] for class_id in range(6)}
        model = Small1DCNN(6).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        model.train()
        for step in range(5000):
            batch_indices, batch_labels = [], []
            for class_id in range(6):
                chosen = generator.choice(by_class[class_id], size=22, replace=True)
                batch_indices.extend(chosen.tolist())
                batch_labels.extend([class_id] * 22)
            order = generator.permutation(len(batch_indices))[:128]
            x = torch.from_numpy(np.asarray(traces[np.asarray(batch_indices)[order]], dtype=np.float32)).to(device)
            x = normalize(x)
            x = x * torch.empty((len(order), 1), device=device).uniform_(0.9, 1.1)
            x = x + torch.randn_like(x) * 0.02
            y = torch.tensor(np.asarray(batch_labels)[order], dtype=torch.long, device=device)
            fraction = step / 4999
            for group in optimizer.param_groups:
                group["lr"] = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * fraction))
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x.unsqueeze(1)), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if (step + 1) % 500 == 0:
                print(f"full 1D-CNN seed={seed} step={step + 1}/5000", flush=True)
        for split in ("validation", "test"):
            query = splits[split]
            prediction, _ = predict(model, traces, query, list(range(6)), device)
            truth = labels[query]
            rows.append(
                {
                    "split": split, "method": "FullTrain-1D-CNN", "seed": seed,
                    "training_samples": len(train), "optimizer_steps": 5000,
                    "accuracy": accuracy_score(truth, prediction),
                    "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                    "macro_f1": f1_score(truth, prediction, labels=list(range(6)), average="macro", zero_division=0),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(common.FORMAL_DIR / "full_1dcnn_reference_raw.csv", index=False)
    frame.groupby(["split", "method"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"), balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    ).reset_index().to_csv(common.FORMAL_DIR / "full_1dcnn_reference_summary.csv", index=False)
    receipt = {
        "status": "complete", "training_samples": len(train), "seeds": [0, 1, 2],
        "optimizer_steps_per_seed": 5000, "parameters": sum(p.numel() for p in Small1DCNN(6).parameters()),
        "elapsed_seconds": time.time() - started,
    }
    (common.FORMAL_DIR / "full_1dcnn_reference_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
