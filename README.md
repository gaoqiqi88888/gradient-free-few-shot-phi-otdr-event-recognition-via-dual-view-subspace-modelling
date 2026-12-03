# Gradient-Free Few-Shot Φ-OTDR Event Recognition via Dual-View Subspace Modelling

Code for **Gradient-Free Few-Shot Φ-OTDR Event Recognition via Dual-View Subspace Modelling**. The manuscript is in preparation. The complete method is **GF-DVS** (Gradient-Free Dual-View Subspace Modelling); **LUC-DINO** names its corrected DINOv3 encoder. This is the current implementation, separate from the earlier DINOv2 project.

GF-DVS classifies a 4096-point vibration trace from a few labelled examples of each known class. It forms log-STFT and reshape images, applies a shared pretrained DINOv3-S/16 encoder with deterministic correction in blocks 9–12, and fits class-specific PCA subspaces. Query decisions use `(2 * STFT_distance + reshape_distance) / 3`. Neural weights remain unchanged; statistical support fitting still occurs.

**The six-class dataset is private and is not included.** This repository contains code and aggregate reference metrics only. It contains no raw signals, labels, split-index arrays, support identities, token caches, fitted support states, per-query predictions, pretrained weights, manuscript files or signal-derived figures. You can run the synthetic tests without data or weights and use the pipeline with your own compatible six-class traces.

## Install and test

Use Python 3.11 or later and an isolated environment. Install a matching PyTorch/torchvision build for your hardware, then:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
luc-dino --help
```

The original numerical environment used PyTorch 2.12.1+cu132, timm 1.0.31 and an RTX 4090. Subsequent CPU and deployment pilots are preserved in `research_archive`; they do not establish equivalence across all hardware or a universal speedup. Dependency lower bounds are installation requirements, not a claim that every version combination was tested. The `gf-dvs` entry point and legacy `luc-dino` entry point invoke the same implementation.

## Obtain pretrained weights separately

Download `model.safetensors` from [timm/vit_small_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/tree/3bf4720a82ec2066db88137180ff1f83a675cef0), following the upstream DINOv3 terms. Place it locally, for example at `weights/model.safetensors`. The loader verifies SHA256:

```text
2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040
```

No automatic download or remote code execution occurs. The MIT licence for this project's original code does not grant rights to upstream weights or private data.

## Input contract

Copy `configs/data.example.json` to `local/data.json` and set paths relative to that JSON file:

```text
traces.npy: float32, shape (N, 4096)
labels.npy: integer class IDs 0..5, shape (N,)
split.npz: integer arrays train, validation, test
```

The disjoint partitions must cover all records once, and training must contain at least 16 traces of each class. The manuscript class order is car, excavation, manual tapping, road breaker, water, noise. For your own data, define what IDs 0..5 mean. The stored sample index is not a calibrated physical time, and reshape rows are not spatial sensing channels.

## Main workflow

```sh
# Extract the current corrected encoder's two views.
luc-dino extract --config local/data.json --weights weights/model.safetensors --output cache/luc --device cuda:0

# One-draw check on validation only.
luc-dino evaluate --config local/data.json --cache cache/luc --seeds 0 --shots 16 --splits validation --output outputs/check --device cuda:0

# Main 20-draw K=1,4,16 evaluation.
luc-dino evaluate --config local/data.json --cache cache/luc --output outputs/main --device cuda:0

# Fit a private support state, then classify new traces.
luc-dino fit --config local/data.json --cache cache/luc --seed 0 --shot 16 --output outputs/state.pt --device cuda:0
luc-dino predict --state outputs/state.pt --traces data/queries.npy --weights weights/model.safetensors --output outputs/query_predictions.npz --device cuda:0
```

Existing output paths are refused. The fitted state contains information derived from your supports and must remain private. Scores are distances, not probabilities; this release implements closed-set classification only.

## Ablations and five baselines

All commands use the same support-order generator and fixed query partitions.

```sh
# Same corrected features and PCA, different view/fusion readout.
luc-dino evaluate --config local/data.json --cache cache/luc --rule equal --output outputs/equal
luc-dino evaluate --config local/data.json --cache cache/luc --rule log_stft --output outputs/stft
luc-dino evaluate --config local/data.json --cache cache/luc --rule reshape64 --output outputs/reshape

# Native DINOv3 for correction ablation and visual baselines.
luc-dino extract --config local/data.json --weights weights/model.safetensors --gamma 0 --output cache/native
luc-dino evaluate --config local/data.json --cache cache/native --output outputs/native
luc-dino evaluate --config local/data.json --cache cache/native --rule simpleshot --output outputs/simpleshot
luc-dino evaluate --config local/data.json --cache cache/native --rule subspacead --output outputs/subspacead

# Waveform baselines: these commands DO train their own neural weights.
python tools/run_neural_baselines.py --config local/data.json --method 1D-CNN --output outputs/cnn
python tools/run_neural_baselines.py --config local/data.json --method CNN-LSTM --output outputs/cnn_lstm
```

The neural defaults use the paper's saved per-K validation choices. Add `--search` to repeat the bounded search over 300/900 updates and learning rates 0.001/0.0003. On a new dataset, reselect settings with its validation data. The two neural architectures are local tested models, not official reproductions of specific DAS papers. SimpleShot and SubspaceAD-style are readout adaptations, not complete reproductions of their source systems.

MiniROCKET uses separately obtained official code to preserve its GPL-3.0 terms:

```sh
python -m pip install -e '.[minirocket]'
git clone https://github.com/angus924/minirocket.git ../minirocket
git -C ../minirocket checkout 0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6
python tools/run_minirocket.py --config local/data.json --official-code ../minirocket/code/minirocket.py --output outputs/minirocket
```

`extract --gamma VALUE --blocks 9 10 11 12` also supports the documented placement/depth/strength interventions. The default four-layer readout remains fixed. Archive separate caches for each setting and use validation for selection.

## Expert-shared version and research sources

Tag `expert-shared-20261203` links the code to the author's locally archived expert-shared manuscript version, including the complete 0–4096 waveform axes in Figure 5. Manuscript documents and signal-derived figures remain local. This label records the version shared with the expert; it does not imply peer-review acceptance.

The portable core, five baseline entry points, configuration templates and synthetic tests are accompanied by [research source snapshots](research_archive/README.md): encoder controls, supporting experimental runners, CPU/GPU resource pilots, CUDA Graph/OpenVINO/attention-backend probes, and figure-generation code. Historical scripts retain their original local dependencies and may access private files at import time. Use the portable core above for a new dataset; read the archive instructions before running historical scripts.

## Results and scope

The paper reports K=16 (96 labelled supports): **94.349 ± 0.956% macro-F1** and **95.797% accuracy** across twenty support draws. The correction adds 0.443 macro-F1 points over the matched native encoder. Both visual baselines have higher mean macro-F1 at K=1. Aggregate results are in `reference_results/closed_summary.csv`.

These are archived private-data results, not results produced by the synthetic tests. The split has 23,389 training, 5,013 validation and 5,013 test records. Validation labels and historical test inspection contributed to development; 96 labels are the budget of one fitted classifier, not the total study annotation budget. External visual pretraining contributes additional information. No independent-site transfer, field alarm system, universal speedup or unknown-event rejection is established.

See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for precision, seed and verification details; [THIRD_PARTY.md](THIRD_PARTY.md) for attribution. Cite the exact commit/tag and the manuscript status. No publication DOI is assigned here.
