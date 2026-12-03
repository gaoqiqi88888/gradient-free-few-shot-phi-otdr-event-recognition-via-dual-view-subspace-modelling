from __future__ import annotations

import json
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

import formal_common as common


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.mean(values)),
        "sd": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


@torch.inference_mode()
def extract_three_views(model, traces: np.ndarray, device: torch.device) -> None:
    for representation in common.REPRESENTATIONS:
        images = common.screen.make_images(traces, representation, 168, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            layers = model.get_intermediate_layers(images, n=[8, 9, 10, 11])
            features = torch.stack(layers).mean(dim=0)
            features = F.normalize(features.float(), dim=-1)
        features.cpu().half().numpy()


def load_support(seed: int, shot: int, device: torch.device):
    protocol = common.load_protocol()
    orders = {
        int(key): {int(class_id): values for class_id, values in classes.items()}
        for key, classes in protocol["formal"]["support_orders"].items()
    }
    support = {}
    stored_bytes = 0
    for representation in common.REPRESENTATIONS:
        indices = np.load(common.feature_paths(representation)[0])
        matrix = np.load(common.feature_paths(representation)[1], mmap_mode="r")
        row_map = {int(index): row for row, index in enumerate(indices)}
        support[representation] = {}
        for class_id in range(6):
            ids = orders[seed][class_id][:shot]
            values = np.asarray(matrix[[row_map[int(index)] for index in ids]], dtype=np.float32)
            stored_bytes += int(values.size * np.dtype(np.float16).itemsize)
            support[representation][class_id] = torch.from_numpy(values).to(device).reshape(
                -1, values.shape[-1]
            )
    return support, stored_bytes


def build_models(support, device: torch.device):
    cfg = common.screen_args(str(device))
    models = {}
    for representation in common.REPRESENTATIONS:
        models[representation] = {}
        for class_id in range(6):
            values = support[representation][class_id]
            pca = common.screen.fit_pca(values, cfg.pca_variance, cfg.pca_rank_cap)
            models[representation][class_id] = pca
    return models


def score_queries(support, models, query):
    scope_by_view = []
    rejection = None
    for representation in common.REPRESENTATIONS:
        class_scores = []
        memory_scores = []
        for class_id in range(6):
            scores = common.class_scores(
                query[representation],
                support[representation][class_id],
                models[representation][class_id],
            )
            class_scores.append(scores["scope_mean"])
            memory_scores.append(scores["memory_mean"])
        scope_by_view.append(np.stack(class_scores, axis=1))
        if representation == "reshape64":
            rejection = np.stack(memory_scores, axis=1)
    class_matrix = np.mean(np.stack(scope_by_view), axis=0)
    np.argmin(class_matrix, axis=1)
    np.min(rejection, axis=1)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    traces = np.load(common.DATA_DIR / "traces.npy", mmap_mode="r")
    test_indices = np.load(common.SPLIT_PATH)["test"]
    started = time.perf_counter()
    model = common.screen.load_backbone(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - started

    timing = {}
    peak = {}
    for batch_size, repetitions in ((1, 10), (24, 5)):
        batch = np.asarray(traces[test_indices[:batch_size]], dtype=np.float32)
        extract_three_views(model, batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        values = []
        for _ in range(repetitions):
            before = time.perf_counter()
            extract_three_views(model, batch, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            values.append((time.perf_counter() - before) * 1000.0 / batch_size)
        timing[f"three_view_feature_ms_per_trace_batch{batch_size}"] = summarize(values)
        peak[f"three_view_feature_peak_allocated_bytes_batch{batch_size}"] = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        )

    support, support_bytes = load_support(seed=0, shot=16, device=device)
    build_values = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    models = None
    for _ in range(3):
        before = time.perf_counter()
        models = build_models(support, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        build_values.append((time.perf_counter() - before) * 1000.0)
    support_peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None

    query_count = 512
    query = {}
    for representation in common.REPRESENTATIONS:
        indices = np.load(common.feature_paths(representation)[0])
        matrix = np.load(common.feature_paths(representation)[1], mmap_mode="r")
        row_map = {int(index): row for row, index in enumerate(indices)}
        rows = [row_map[int(index)] for index in test_indices[:query_count]]
        query[representation] = torch.from_numpy(
            np.asarray(matrix[rows], dtype=np.float32)
        ).to(device)
    score_queries(support, models, query)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    score_values = []
    for _ in range(5):
        before = time.perf_counter()
        score_queries(support, models, query)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        score_values.append((time.perf_counter() - before) * 1000.0 / query_count)
    score_peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None

    main_feature_bytes = sum(
        common.feature_paths(name)[1].stat().st_size for name in common.REPRESENTATIONS
    )
    receipt = {
        "status": "complete",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "precision": "autocast FP16 backbone; FP32 normalization/PCA; FP16 support similarity",
        "gradient_updates_on_otdr": 0,
        "support_seed": 0,
        "shot": 16,
        "support_trace_count": 96,
        "backbone_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "backbone_weight_bytes": common.screen.WEIGHT_PATH.stat().st_size,
        "backbone_load_seconds": load_seconds,
        "support_library_fp16_bytes": support_bytes,
        "full_cached_mid_feature_bytes": main_feature_bytes,
        "support_build_ms": summarize(build_values),
        "score_ms_per_trace_batch512": summarize(score_values),
        "timing": timing,
        "peak_allocated_bytes": {
            **peak,
            "support_build": support_peak,
            "score_batch512": score_peak,
        },
        "measurement_limit": "single workstation timing; excludes data acquisition and disk cache construction",
    }
    (common.FORMAL_DIR / "compute_cost.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
