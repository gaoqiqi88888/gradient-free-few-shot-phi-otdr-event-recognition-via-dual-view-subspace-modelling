from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

import formal_common as common


def add_noise(batch: np.ndarray, indices: np.ndarray, snr: int, draw: int) -> np.ndarray:
    output = np.asarray(batch, dtype=np.float32).copy()
    centered = output - output.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(centered * centered, axis=1, keepdims=True)).clip(1e-6)
    for row, index in enumerate(indices):
        generator = np.random.default_rng(94000 + int(index) + snr * 100 + draw * 1000003)
        noise = generator.standard_normal(output.shape[1]).astype(np.float32)
        noise = noise / np.sqrt(np.mean(noise * noise)).clip(1e-6)
        output[row] += noise * rms[row] / (10 ** (snr / 20))
    return output


@torch.inference_mode()
def extract_query(model, traces, indices, representation, snr, draw, device):
    output = []
    for start in range(0, len(indices), 24):
        batch_indices = indices[start : start + 24]
        batch = add_noise(
            np.asarray(traces[batch_indices], dtype=np.float32), batch_indices, snr, draw
        )
        images = common.screen.make_images(batch, representation, 168, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'
        ):
            layers = model.get_intermediate_layers(images, n=[8, 9, 10, 11])
            features = torch.stack(layers).mean(dim=0)
            features = F.normalize(features.float(), dim=-1)
        output.append(features.cpu().half().numpy())
    return np.concatenate(output)


def score_view(query_np, representation, orders, device):
    original_indices = np.load(common.feature_paths(representation)[0])
    support_mid = np.load(common.feature_paths(representation)[1], mmap_mode='r')
    support_map = {int(index): row for row, index in enumerate(original_indices)}
    query = torch.from_numpy(np.asarray(query_np, dtype=np.float32)).to(device)
    scope = np.zeros((len(common.SEEDS), len(query_np), 6), dtype=np.float32)
    memory = np.zeros_like(scope)
    cfg = common.screen_args(str(device))
    for seed_pos, seed in enumerate(common.SEEDS):
        for class_id in range(6):
            support_ids = orders[seed][class_id][:16]
            rows = [support_map[int(index)] for index in support_ids]
            support = torch.from_numpy(np.asarray(support_mid[rows], dtype=np.float32)).to(device)
            support = support.reshape(-1, support.shape[-1])
            pca = common.screen.fit_pca(support, cfg.pca_variance, cfg.pca_rank_cap)
            scores = common.class_scores(query, support, pca)
            scope[seed_pos, :, class_id] = scores['scope_mean']
            memory[seed_pos, :, class_id] = scores['memory_mean']
    return scope, memory


def evaluate(class_matrix, rejection, labels, snr, draw):
    closed_rows = []
    open_rows = []
    for seed_pos, seed in enumerate(common.SEEDS):
        prediction = np.argmin(class_matrix[seed_pos], axis=1)
        closed_rows.append(
            {
                'snr_db': snr,
                'draw': draw,
                'seed': seed,
                'shot': 16,
                'accuracy': accuracy_score(labels, prediction),
                'balanced_accuracy': balanced_accuracy_score(labels, prediction),
                'macro_f1': f1_score(
                    labels, prediction, labels=list(range(6)), average='macro', zero_division=0
                ),
            }
        )
        for unknown in common.EVENT_LABELS:
            known = [class_id for class_id in range(6) if class_id != unknown]
            known_array = np.asarray(known)
            pred = known_array[np.argmin(class_matrix[seed_pos, :, known], axis=0)]
            score = np.min(rejection[seed_pos, :, known], axis=0)
            unknown_mask = labels == unknown
            known_mask = ~unknown_mask
            binary = unknown_mask.astype(int)
            open_rows.append(
                {
                    'snr_db': snr,
                    'draw': draw,
                    'seed': seed,
                    'shot': 16,
                    'unknown_class': common.CLASS_NAMES[unknown],
                    'auroc': roc_auc_score(binary, score),
                    'aupr': average_precision_score(binary, score),
                    'fpr95': common.screen.fpr_at_95_tpr(binary, score),
                    'oscr': common.screen.oscr_score(
                        labels[known_mask], pred[known_mask], score[known_mask], score[unknown_mask]
                    ),
                    'known_macro_f1': f1_score(
                        labels[known_mask], pred[known_mask], labels=known,
                        average='macro', zero_division=0,
                    ),
                }
            )
    return closed_rows, open_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--snr', type=int, choices=[20, 10, 0], required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    started = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    protocol = common.load_protocol()
    orders = {
        int(seed): {int(class_id): values for class_id, values in classes.items()}
        for seed, classes in protocol['formal']['support_orders'].items()
    }
    traces = np.load(common.DATA_DIR / 'traces.npy', mmap_mode='r')
    query_indices = np.load(common.SPLIT_PATH)['test'].astype(np.int64)
    labels = np.load(common.DATA_DIR / 'labels.npy')[query_indices]
    model = common.screen.load_backbone(device)
    root = common.FORMAL_DIR / 'noise_repeats'
    root.mkdir(exist_ok=True)
    closed_rows = []
    open_rows = []
    existing_closed = pd.read_csv(common.FORMAL_DIR / 'stress_results' / f'noise{args.snr}_closed.csv')
    existing_open = pd.read_csv(common.FORMAL_DIR / 'stress_results' / f'noise{args.snr}_open.csv')
    for record in existing_closed.to_dict('records'):
        closed_rows.append({'snr_db': args.snr, 'draw': 0, **{k: v for k, v in record.items() if k != 'condition'}})
    for record in existing_open.to_dict('records'):
        open_rows.append({'snr_db': args.snr, 'draw': 0, **{k: v for k, v in record.items() if k != 'condition'}})

    for draw in range(1, 5):
        view_scope = []
        rejection = None
        for representation in common.REPRESENTATIONS:
            query = extract_query(
                model, traces, query_indices, representation, args.snr, draw, device
            )
            scope, memory = score_view(query, representation, orders, device)
            view_scope.append(scope)
            if representation == 'reshape64':
                rejection = memory
            del query, scope, memory
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        class_matrix = np.mean(np.stack(view_scope), axis=0)
        closed, opened = evaluate(class_matrix, rejection, labels, args.snr, draw)
        closed_rows.extend(closed)
        open_rows.extend(opened)
        pd.DataFrame(closed_rows).to_csv(root / f'noise{args.snr}_closed_raw.csv', index=False)
        pd.DataFrame(open_rows).to_csv(root / f'noise{args.snr}_open_raw.csv', index=False)
        print(f'SNR={args.snr} draw={draw} complete', flush=True)

    receipt = {
        'status': 'complete',
        'snr_db': args.snr,
        'draws': 5,
        'support_seeds': 5,
        'closed_rows': len(closed_rows),
        'open_rows': len(open_rows),
        'elapsed_seconds': time.time() - started,
        'noise_sharing': 'same trace-level draw across representations and support seeds',
    }
    (root / f'noise{args.snr}_receipt.json').write_text(
        json.dumps(receipt, indent=2), encoding='utf-8'
    )
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
