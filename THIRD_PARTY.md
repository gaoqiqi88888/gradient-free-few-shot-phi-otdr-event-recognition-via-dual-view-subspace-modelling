# Attribution and distribution boundaries

- **DINOv3**: Siméoni et al., *DINOv3*, arXiv:2508.10104. Architecture implementation comes from [timm](https://github.com/huggingface/pytorch-image-models); pretrained checkpoint is obtained separately from `timm/vit_small_patch16_dinov3.lvd1689m`. Consult upstream DINOv3 weight terms. No upstream source or checkpoint is vendored here.
- **SubspaceAD**: Lendering, Akdag and Bondarau, *SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling*, CVPR2026. Its subspace/residual principle informs the class-specific adaptation. Our readout and OTDR task are not the original industrial anomaly-detection system.
- **SimpleShot**: Wang et al., arXiv:1911.04623. The nearest-class-mean comparison adapts its readout to native DINOv3 tokens and the present signal views; author-code comparison used commit91c262718fe66837c6f6e90b831fca96123654b4.
- **MiniROCKET**: Dempster, Schmidt and Webb, KDD2021, DOI10.1145/3447548.3467231. Obtain the official GPL-3.0 code separately from [angus924/minirocket](https://github.com/angus924/minirocket) at commit0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6. That code is not relicensed by this repository.
- PyTorch, NumPy, SciPy, pandas and scikit-learn remain subject to their own licences.

This project's original code is MIT-licensed. No licence is granted to the private dataset, pretrained weights, paper text or manuscript figures. Figures adapted from figures4papers have separate CC BY-NC4.0 terms and are not bundled here.
