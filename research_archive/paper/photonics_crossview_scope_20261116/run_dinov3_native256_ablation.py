from pathlib import Path

import run_dinov3_backbone_ablation as experiment


experiment.IMAGE_SIZE = 256
experiment.OUT = (
    experiment.PROJECT / "backbone_ablation_dinov3_native256_20261116"
)
experiment.FEATURES = experiment.OUT / "features"
experiment.SCORES = experiment.OUT / "scores"


if __name__ == "__main__":
    experiment.main()
