# Numerical and protocol contract

The published package is a portable extraction of the original experiment implementation. It avoids the original runner chain, which loads private arrays at import time. Importing this package does not load any dataset.

- Views: per-trace mean removal/RMS floor1e-6; periodic Hann128, FFT128, hop32, centred reflection padding, one-sided log1p magnitude; reshape64×64; bilinear192×192; image sample-SD floor1e-6; clip±3/map0–1; RGB replication and ImageNet channel normalisation.
- Encoder: timm DINOv3-S/16,21,586,944 fixed parameters, one class token/four register tokens, native RoPE. Blocks9–12 subtract0.25 of the whole-block patch update projected onto its mean direction. Prefix outputs within that block remain unchanged. Later blocks receive the corrected state.
- Readout: mean raw patch outputs from blocks9–12, before final LayerNorm; FP32 L2 normalisation, FP16 caching, FP32 scoring. CUDA FP16 autocast is active, but native residual states and their mean are FP32 in the tested environment.
- PCA: mean-centred support tokens; q=min(64,N−1,384); three power iterations;99% of squared-singular-value energy within this capped approximation. Tokens are not independent labelled events.
- PCA seed:61000+10000×view+100×draw+10×full_K_index+class. `full_K=[1,2,4,8,16]`, so primary K=[1,4,16] uses indices=[0,2,4].
- Support selection: one NumPy generator seeded41000+draw, sequentially shuffling class0–5 training candidates in stored training-index order. K prefixes are nested; all methods share supports and queries.
- Residuals: Euclidean norm via `sqrt(clamp(||z||²−||zU||²,0))`, mean over144patches, fusion `(2*S+R)/3`. Original extraction batch24, query scoring batch96.
- Uncertainty: means/sample SD across twenty support draws on fixed queries. Shared queries/overlapping supports are not independent field replications.

Seven synthetic CPU tests cover projection, zero-strength identity, prefix preservation, input transforms, nested supports, explicit reconstruction residuals, repeatable fitting and baseline parameter counts. The test function count is seven; several functions check multiple properties.

The bounded local regression in `reference_results/local_regression.json` compares this release to original private cached outputs. All100support-generation combinations match. Both views'24-record encoder outputs match exactly. Three96-query comparisons atK1/4/16,draw0 agree on every prediction; maximum score error is5.960464477539063e-08. Model weights remain unchanged and no gradients are allocated.

This check does not rerun all twenty draws or validate every hardware/software combination. The baseline wrappers preserve the tested architectures and schedules, but their full training runs were not repeated for this release. MiniROCKET is obtained separately at the recorded upstream commit. The synthetic tests cannot reproduce private-data accuracy.

All CLI outputs are local and ignored by Git. Do not publish fitted states: they are derived from private supports. Use a fresh model/cache for each correction setting. Concurrent inference through one hook-modified model instance is not tested.
