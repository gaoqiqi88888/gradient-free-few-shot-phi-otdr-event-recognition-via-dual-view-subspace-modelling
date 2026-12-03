# Research source snapshots

This directory preserves the current study's research code and the historical runner modules it references. `SOURCE_MANIFEST.json` records each archived source and its SHA-256 hash. The source includes earlier model candidates needed to understand the runner chain; their presence does not make them the final GF-DVS method.

| Source area | Purpose |
| --- | --- |
| `dinov3_update_mechanism_20261201` | Late-block update correction and direction, strength and block controls |
| `dinov3_frozen_routes_20261201`, `dinov2_dinov3_tr20_20261201_1753` | Encoder alternatives and backbone comparison |
| `luc_dino_reconstruction_20261201`, `luc_results_restructure_20261202_1110`, `luc_core_focus_20261202_1235` | Main results, visual baseline alignment, ablations and resource measurements |
| `cpu_resources_20261203` | Matched-support CPU pilot |
| `inference_speed_20261203` | Fused-view inference, vectorised scoring, CUDA Graph, OpenVINO and timing confirmation |
| `gpu_resolution_pilot_20261203`, `flash_attention_setup_20261203` | Resolution, runtime and attention-backend pilots |
| `gf_dvs_fig5_fullaxis_20261203`, `gf_dvs_rename_20261203`, `luc_*` plotting scripts | Figure sources, including complete Figure 5 waveforms |
| Other dated directories | Historical dependencies referenced by the experimental runners |

## Running code

Use the installed `gf-dvs` / `luc-dino` CLI and `tools/` entry points for a portable implementation. These historical snapshots retain original Windows/WSL paths, device selections, optional software dependencies and private artifact requirements. Some load data or run work at module import. Inspect a script before invoking it; do not import all archived modules as a test suite. They are source evidence, not a self-contained benchmark distribution.

For the inference pilots, `test_speed.py` creates local fitted-state and reference-score files; `test_engines.py` and `confirm.py` consume them. A CUDA Graph captures fixed-shape inference and support-state tensors. Changing the support set requires fitting the new class state and recapturing the graph, not neural gradient updates. Device, precision, preprocessing and timing boundaries remain those recorded by each runner.

No private traces, labels, partition arrays, support/query identities, feature caches, fitted states, weights, generated plots or sample-level predictions accompany these scripts. Required private artifacts cannot be downloaded from this repository. Outputs generated with your own data must remain ignored by Git. Third-party packages and checkpoints must be obtained separately under their own licences; no vendor runtime is bundled here.

The figures can be regenerated only with suitable local input data. A plotting script is not the figure data. The expert-shared manuscript and its figure files remain in the author's private archive.
