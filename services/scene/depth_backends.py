#!/usr/bin/env python3
"""Pluggable single-image metric depth backends (MoGe-2 and Apple Depth Pro 2)
for AlicePet Picture-World.

Both backends return the same right-handed camera-space bundle (+X right, +Y up, -Z forward):
  - depth_raw:   (H, W) float32 metric forward Z in meters
  - points_cam:  (H, W, 3) float64 3D points in camera space
  - normals_cam: (H, W, 3) float64 unit surface normals facing the camera (+Y up on floor)
  - valid:       (H, W) bool mask of finite in-range depths
  - fov_y_deg:   float vertical FOV in degrees
  - load_ms / infer_ms / device_str
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch


@dataclass
class DepthEstimationResult:
    depth_raw: np.ndarray        # (H, W) float32
    points_cam: np.ndarray       # (H, W, 3) float64
    normals_cam: np.ndarray      # (H, W, 3) float64
    valid: np.ndarray            # (H, W) bool
    fov_y_deg: float
    load_ms: float
    infer_ms: float
    device_str: str
    backend: str
    model_id: str


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(device_arg)


def depth_to_points_and_normals_cam(
    depth: np.ndarray,
    f_px: float,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unprojects forward-Z metric depth `(H, W)` to right-handed camera-space points and
    smooth edge-preserving unit normals (+X right, +Y up, -Z forward)."""
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    z = np.where(valid, depth.astype(np.float64), 48.0)

    x_cam = (xs + 0.5 - w * 0.5) / f_px * z
    y_cam = -(ys + 0.5 - h * 0.5) / f_px * z
    z_cam = -z
    points_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

    # Light bilateral smoothing ONLY for normal estimation so flat floors have clean
    # upward normals while sharp object boundaries remain preserved.
    d_for_norm = np.where(valid, np.clip(depth, 0.1, 48.0), 48.0).astype(np.float32)
    d_smooth = cv2.bilateralFilter(d_for_norm, d=7, sigmaColor=0.12, sigmaSpace=5.0).astype(np.float64)
    p_s = np.stack([
        (xs + 0.5 - w * 0.5) / f_px * d_smooth,
        -(ys + 0.5 - h * 0.5) / f_px * d_smooth,
        -d_smooth,
    ], axis=-1)

    dp_dx = np.zeros_like(p_s)
    dp_dy = np.zeros_like(p_s)
    dp_dx[:, 1:-1] = p_s[:, 2:] - p_s[:, :-2]
    dp_dx[:, 0] = p_s[:, 1] - p_s[:, 0]
    dp_dx[:, -1] = p_s[:, -1] - p_s[:, -2]
    dp_dy[1:-1, :] = p_s[2:, :] - p_s[:-2, :]
    dp_dy[0, :] = p_s[1, :] - p_s[0, :]
    dp_dy[-1, :] = p_s[-1, :] - p_s[-2, :]

    # Right-hand rule: dp_dy (down, -Y) x dp_dx (right, +X) points toward camera (+Z) and up (+Y) on floors.
    normals = np.cross(dp_dy, dp_dx)
    n_len = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, np.maximum(n_len, 1e-8))
    return points_cam, normals


def infer_moge2(
    rgb: np.ndarray,
    model_id: str = "Ruicheng/moge-2-vits-normal",
    device_arg: str = "auto",
) -> DepthEstimationResult:
    from moge.model.v2 import MoGeModel

    t0 = time.monotonic()
    device = _resolve_device(device_arg)
    print(f"[Scene/MoGe-2] Loading {model_id} on {device}...", flush=True)
    model = MoGeModel.from_pretrained(model_id).to(device).eval()
    load_ms = (time.monotonic() - t0) * 1000.0

    img_tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
    t1 = time.monotonic()
    try:
        with torch.no_grad():
            output = model.infer(img_tensor, use_fp16=False)
    except Exception as e:
        if device.type == "mps":
            print(f"[Scene/MoGe-2] MPS infer fallback to CPU ({e})", flush=True)
            device = torch.device("cpu")
            model = model.to(device)
            img_tensor = img_tensor.to(device)
            with torch.no_grad():
                output = model.infer(img_tensor, use_fp16=False)
        else:
            raise
    infer_ms = (time.monotonic() - t1) * 1000.0

    points_cv = output["points"].detach().cpu().numpy().astype(np.float64)
    depth_raw = output["depth"].detach().cpu().numpy().astype(np.float32)
    mask = output["mask"].detach().cpu().numpy().astype(bool)
    intrinsics = output["intrinsics"].detach().cpu().numpy().astype(np.float64)
    normals_cv = output["normal"].detach().cpu().numpy().astype(np.float64) if "normal" in output else None

    fy = float(intrinsics[1, 1])
    fov_y_deg = float(np.clip(np.degrees(2.0 * math.atan(0.5 / max(fy, 1e-4))), 20.0, 90.0))

    points_cam = np.stack([points_cv[..., 0], -points_cv[..., 1], -points_cv[..., 2]], axis=-1)
    valid = mask & np.isfinite(depth_raw) & (depth_raw > 0.1) & (depth_raw < 49.0)

    if normals_cv is not None:
        normals_cam = np.stack([normals_cv[..., 0], -normals_cv[..., 1], -normals_cv[..., 2]], axis=-1)
        nz = normals_cam[mask, 1]
        nz = nz[nz != 0]
        if len(nz) > 0 and float(np.median(nz)) < -0.5:
            normals_cam = -normals_cam
    else:
        _, normals_cam = depth_to_points_and_normals_cam(
            depth_raw, f_px=fy * rgb.shape[0], valid=valid
        )

    return DepthEstimationResult(
        depth_raw=depth_raw,
        points_cam=points_cam,
        normals_cam=normals_cam,
        valid=valid,
        fov_y_deg=fov_y_deg,
        load_ms=load_ms,
        infer_ms=infer_ms,
        device_str=str(device),
        backend="moge2",
        model_id=model_id,
    )


def _preferred_mps_precision() -> torch.dtype:
    """Uses native hardware float16 on Apple M1 (which lacks native bfloat16 GPU ALUs
    and emulates bf16 ~25-35% slower); uses bfloat16 on M2+."""
    import subprocess
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if "Apple M1" in brand:
            return torch.float16
    except Exception:
        pass
    return torch.bfloat16


def infer_depthpro2(
    rgb: np.ndarray,
    model_id: str = "depthpro2-b",
    device_arg: str = "auto",
    cached_model=None,
    max_infer_dim: int = 1440,
) -> tuple[DepthEstimationResult, tuple]:
    """Runs Apple Depth Pro 2 (returns `(result, (model, transform, device))` so batch scripts
    can reuse the loaded weights across multiple rooms).

    Speed optimizations:
      1. Auto-selects native `float16` on Apple M1 MPS (25-35% faster than emulated `bfloat16`,
         with identical edge sharpness and depth values).
      2. For >`max_infer_dim` images (e.g. 2K/4K photos), estimates `f_px` on the original image
         aspect/resolution first (avoiding FOV scale drift), runs depth at `max_infer_dim`, and
         upscales back with nearest interpolation to preserve crisp silhouettes.
    """
    from depth_pro_2 import create_model_and_transforms

    if cached_model is None:
        t0 = time.monotonic()
        device = _resolve_device(device_arg)
        precision = torch.float32 if device.type == "cpu" else _preferred_mps_precision()
        print(f"[Scene/DepthPro2] Loading {model_id} on {device} ({precision})...", flush=True)
        model, transform = create_model_and_transforms(model_id, device=device, precision=precision)
        load_ms = (time.monotonic() - t0) * 1000.0
    else:
        model, transform, device = cached_model
        load_ms = 0.0

    orig_h, orig_w = rgb.shape[:2]
    rgb_writable = np.array(rgb, copy=True) if not rgb.flags.writeable else rgb
    t1 = time.monotonic()
    with torch.no_grad():
        if max_infer_dim > 0 and max(orig_h, orig_w) > max_infer_dim:
            scale = max_infer_dim / float(max(orig_h, orig_w))
            inf_w = max(64, int(round(orig_w * scale)))
            inf_h = max(64, int(round(orig_h * scale)))
            # Estimate focal length at full resolution first (tiny FOV net, prevents FOV drift)
            f_px_orig = float(model.fov.focal_length_px(transform(rgb_writable).unsqueeze(0)).detach().float().cpu().item())
            f_px_scaled = f_px_orig * (inf_w / float(orig_w))
            small = cv2.resize(rgb_writable, (inf_w, inf_h), interpolation=cv2.INTER_AREA)
            pred = model.infer(transform(small), f_px=f_px_scaled)
            depth_small = pred["depth"].detach().float().cpu().numpy().astype(np.float32)
            depth_raw = cv2.resize(depth_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            f_px = f_px_orig
        else:
            pred = model.infer(transform(rgb_writable), f_px=None)
            depth_raw = pred["depth"].detach().float().cpu().numpy().astype(np.float32)
            f_px = float(pred["focallength_px"].detach().float().cpu().item())
    if device.type == "mps":
        torch.mps.synchronize()
    infer_ms = (time.monotonic() - t1) * 1000.0

    h, _w = depth_raw.shape
    fov_y_deg = float(np.clip(np.degrees(2.0 * math.atan((h * 0.5) / max(f_px, 1e-4))), 20.0, 90.0))
    valid = np.isfinite(depth_raw) & (depth_raw > 0.1) & (depth_raw < 49.0)
    points_cam, normals_cam = depth_to_points_and_normals_cam(depth_raw, f_px=f_px, valid=valid)

    res = DepthEstimationResult(
        depth_raw=depth_raw,
        points_cam=points_cam,
        normals_cam=normals_cam,
        valid=valid,
        fov_y_deg=fov_y_deg,
        load_ms=load_ms,
        infer_ms=infer_ms,
        device_str=str(device),
        backend="depthpro2",
        model_id=model_id,
    )
    return res, (model, transform, device)
