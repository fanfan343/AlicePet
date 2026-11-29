#!/usr/bin/env python3
"""Apple Depth Pro 2 single-image metric depth backend for AlicePet Picture-World.

Returns right-handed camera-space geometry (+X right, +Y up, -Z forward):
  - depth_raw:   (H, W) float32 metric forward Z in meters
  - points_cam:  (H, W, 3) float64 3D points in camera space
  - normals_cam: (H, W, 3) float64 unit surface normals facing the camera (+Y up on floor)
  - valid:       (H, W) bool mask of finite in-range depths
  - fov_y_deg:   float vertical FOV in degrees
"""

from __future__ import annotations

import math
import subprocess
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
    model_id: str


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(device_arg)


def _preferred_mps_precision() -> torch.dtype:
    """Uses native hardware float16 on Apple M1 (which lacks native bfloat16 GPU ALUs
    and emulates bf16 ~25-35% slower); uses bfloat16 on M2+."""
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if "Apple M1" in brand:
            return torch.float16
    except Exception:
        pass
    return torch.bfloat16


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

    normals = np.cross(dp_dy, dp_dx)
    n_len = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, np.maximum(n_len, 1e-8))
    return points_cam, normals


def infer_depthpro2(
    rgb: np.ndarray,
    model_id: str = "depthpro2-b",
    device_arg: str = "auto",
    cached_model=None,
    max_infer_dim: int = 1440,
) -> tuple[DepthEstimationResult, tuple]:
    """Runs Apple Depth Pro 2 with M1 fp16 auto-selection and FOV-preserving resolution cap."""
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
            f_px_orig = float(
                model.fov.focal_length_px(transform(rgb_writable).unsqueeze(0)).detach().float().cpu().item()
            )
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
        model_id=model_id,
    )
    return res, (model, transform, device)
