"""Deterministic transforms used by the manuscript implementation."""
import numpy as np
import torch
from torch.nn import functional as F

VIEWS = ("log_stft", "reshape64")


@torch.inference_mode()
def make_images(traces, view, device="cpu"):
    """Convert N x 4096 stored traces into N x 3 x 192 x 192 images."""
    array = np.asarray(traces, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 4096 or not np.isfinite(array).all():
        raise ValueError("Expected finite traces with shape (N, 4096).")
    if view not in VIEWS:
        raise ValueError(f"Unknown view: {view}")
    x = torch.from_numpy(array).to(device)
    x = x - x.mean(dim=1, keepdim=True)
    x = x / x.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    if view == "log_stft":
        window = torch.hann_window(128, device=device)
        spectrum = torch.stft(x, n_fft=128, hop_length=32, win_length=128,
                              window=window, center=True, return_complex=True)
        pixels = torch.log1p(spectrum.abs())
    else:
        pixels = x.reshape(-1, 64, 64)
    pixels = F.interpolate(pixels.unsqueeze(1), size=(192, 192), mode="bilinear", align_corners=False)[:, 0]
    flat = pixels.flatten(1)
    mean = flat.mean(1).view(-1, 1, 1)
    std = flat.std(1).clamp_min(1e-6).view(-1, 1, 1)
    pixels = (((pixels - mean) / std).clamp(-3, 3) + 3) / 6
    pixels = pixels.unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (pixels - mean) / std
