from __future__ import annotations

import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch import nn

import formal_common as common


class Small1DCNN(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, classes)

    def forward(self, x):
        return self.classifier(self.features(x).squeeze(-1))


def normalize(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=1, keepdim=True)
    return x / x.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)


def train_model(traces, labels, indices, known, seed, device, steps=300):
    torch.manual_seed(70000 + seed)
    random.seed(70000 + seed)
    np.random.seed(70000 + seed)
    model = Small1DCNN(len(known)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    class_to_local = {class_id: pos for pos, class_id in enumerate(known)}
    by_class = {class_id: np.asarray([index for index in indices if labels[index] == class_id]) for class_id in known}
    generator = np.random.default_rng(71000 + seed)
    model.train()
    for step in range(steps):
        batch_indices, batch_labels = [], []
        per_class = max(2, math.ceil(64 / len(known)))
        for class_id in known:
            chosen = generator.choice(by_class[class_id], size=per_class, replace=True)
            batch_indices.extend(chosen.tolist())
            batch_labels.extend([class_to_local[class_id]] * per_class)
        order = generator.permutation(len(batch_indices))[:64]
        x = torch.from_numpy(np.asarray(traces[np.asarray(batch_indices)[order]], dtype=np.float32)).to(device)
        x = normalize(x)
        amplitude = torch.empty((len(order), 1), device=device).uniform_(0.9, 1.1)
        x = x * amplitude + torch.randn_like(x) * 0.02
        y = torch.tensor(np.asarray(batch_labels)[order], dtype=torch.long, device=device)
        fraction = step / max(steps - 1, 1)
        learning_rate = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * fraction))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x.unsqueeze(1)), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model, class_to_local


@torch.inference_mode()
def predict(model, traces, indices, known, device):
    model.eval()
    logits = []
    for start in range(0, len(indices), 256):
        x = torch.from_numpy(np.asarray(traces[indices[start : start + 256]], dtype=np.float32)).to(device)
        x = normalize(x)
        logits.append(model(x.unsqueeze(1)).float().cpu())
    logits = torch.cat(logits)
    local = logits.argmax(dim=1).numpy()
    prediction = np.asarray(known)[local]
    unknown_score = (-torch.logsumexp(logits, dim=1)).numpy()
    return prediction, unknown_score


def main() -> None:
    started = time.time()
    protocol = common.load_protocol()
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    labels = np.load(common.DATA_DIR / "labels.npy")
    splits = np.load(common.SPLIT_PATH)
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol["formal"]["support_orders"].items()
    }
    closed_rows, open_rows = [], []
    for seed in common.SEEDS:
        for shot in common.SHOTS:
            support = [index for class_id in range(6) for index in orders[seed][class_id][:shot]]
            closed_model, _ = train_model(traces, labels, support, list(range(6)), seed * 10 + shot, device)
            for split in ("validation", "test"):
                query = splits[split]
                prediction, _ = predict(closed_model, traces, query, list(range(6)), device)
                truth = labels[query]
                closed_rows.append(
                    {
                        "split": split, "method": "FewShot-1D-CNN", "seed": seed, "shot": shot,
                        "accuracy": accuracy_score(truth, prediction),
                        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                        "macro_f1": f1_score(truth, prediction, labels=list(range(6)), average="macro", zero_division=0),
                    }
                )
            for unknown in common.EVENT_LABELS:
                known = [class_id for class_id in range(6) if class_id != unknown]
                known_support = [index for class_id in known for index in orders[seed][class_id][:shot]]
                model, _ = train_model(
                    traces, labels, known_support, known, seed * 1000 + shot * 10 + unknown, device
                )
                for split in ("validation", "test"):
                    query = splits[split]
                    truth = labels[query]
                    prediction, score = predict(model, traces, query, known, device)
                    unknown_mask = truth == unknown
                    known_mask = ~unknown_mask
                    binary = unknown_mask.astype(int)
                    open_rows.append(
                        {
                            "split": split, "method": "FewShot-1D-CNN", "seed": seed, "shot": shot,
                            "unknown_class": common.CLASS_NAMES[unknown],
                            "auroc": roc_auc_score(binary, score),
                            "aupr": average_precision_score(binary, score),
                            "fpr95": common.screen.fpr_at_95_tpr(binary, score),
                            "oscr": common.screen.oscr_score(
                                truth[known_mask], prediction[known_mask], score[known_mask], score[unknown_mask]
                            ),
                            "known_macro_f1": f1_score(
                                truth[known_mask], prediction[known_mask], labels=known, average="macro", zero_division=0
                            ),
                        }
                    )
            print(f"FewShot-1D-CNN seed={seed} shot={shot}", flush=True)
    closed = pd.DataFrame(closed_rows)
    opened = pd.DataFrame(open_rows)
    closed.to_csv(common.FORMAL_DIR / "fewshot_1dcnn_closed_raw.csv", index=False)
    opened.to_csv(common.FORMAL_DIR / "fewshot_1dcnn_open_raw.csv", index=False)
    closed.groupby(["split", "method", "shot"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    ).reset_index().to_csv(common.FORMAL_DIR / "fewshot_1dcnn_closed_summary.csv", index=False)
    seed_open = opened.groupby(["split", "method", "shot", "seed"]).agg(
        auroc=("auroc", "mean"), aupr=("aupr", "mean"), fpr95=("fpr95", "mean"),
        oscr=("oscr", "mean"), known_macro_f1=("known_macro_f1", "mean"),
    ).reset_index()
    seed_open.groupby(["split", "method", "shot"]).agg(
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        aupr_mean=("aupr", "mean"), fpr95_mean=("fpr95", "mean"),
        oscr_mean=("oscr", "mean"), oscr_sd=("oscr", "std"),
        known_macro_f1_mean=("known_macro_f1", "mean"),
    ).reset_index().to_csv(common.FORMAL_DIR / "fewshot_1dcnn_open_summary.csv", index=False)
    parameters = sum(parameter.numel() for parameter in Small1DCNN(6).parameters())
    receipt = {
        "status": "complete", "parameters_six_class": parameters, "optimizer_steps_per_model": 300,
        "models_trained": len(common.SEEDS) * len(common.SHOTS) * 6,
        "closed_rows": len(closed), "open_rows": len(opened), "elapsed_seconds": time.time() - started,
    }
    (common.FORMAL_DIR / "fewshot_1dcnn_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
