#!/usr/bin/env python3
"""Side-by-side benchmark & visual comparison: MoGe-2 vs Apple Depth Pro 2
across AlicePet Picture-World test rooms.

Outputs under scenes/_test/_compare_dp2/:
  - <room>/compare_sheet.png  (RGB, MoGe-2 raw depth, DepthPro2 raw depth,
                               MoGe-2 walkable, DepthPro2 walkable, edge-zoom crop)
  - summary.json              (timing, FOV, camera height, floor RMSE, walkable area, edge metrics)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import depth_backends
import estimate_scene
import scene_geometry
import scene_grid
import scene_qc


def _load_font(size: int):
    for p in ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default(size=size)


def _colorize_depth(depth: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    d_vis = np.clip(depth, d_min, d_max)
    norm = ((1.0 - (d_vis - d_min) / max(d_max - d_min, 1e-3)) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _edge_metrics(depth_raw: np.ndarray, rgb: np.ndarray) -> dict[str, float]:
    """Measures how crisp depth discontinuities are and how tightly they align with RGB edges."""
    d = np.clip(depth_raw, 0.1, 48.0).astype(np.float32)
    k3 = np.ones((3, 3), np.uint8)
    rel_jump = (cv2.dilate(d, k3) - cv2.erode(d, k3)) / np.maximum(cv2.erode(d, k3), 0.1)
    jump_mask = rel_jump > 0.05

    # Flying-pixel ratio: pixels in a 1-3px band whose depth is strictly intermediate (not near either side)
    d_min5 = cv2.erode(d, np.ones((5, 5), np.uint8))
    d_max5 = cv2.dilate(d, np.ones((5, 5), np.uint8))
    span = d_max5 - d_min5
    mid = (span > 0.25 * np.maximum(d_min5, 0.1)) & (d > d_min5 + 0.18 * span) & (d < d_max5 - 0.18 * span)
    band = span > 0.25 * np.maximum(d_min5, 0.1)
    flying_ratio = float(mid.sum()) / max(int(band.sum()), 1)

    # RGB edge alignment: fraction of strong depth jumps within 2px of a strong RGB gradient
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    rgb_edge = np.hypot(gx, gy) > 45.0
    rgb_edge_near = cv2.dilate(rgb_edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    rgb_align = float((jump_mask & rgb_edge_near).sum()) / max(int(jump_mask.sum()), 1)

    return {
        "flyingPixelRatio": round(flying_ratio, 4),
        "rgbEdgeAlignRatio": round(rgb_align, 4),
        "jumpPixelPct": round(float(jump_mask.mean()) * 100.0, 3),
    }


def _run_pipeline(
    est: depth_backends.DepthEstimationResult,
    rgb: np.ndarray,
    bg_path: Path,
    out_dir: Path,
    refine_edges: bool,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = rgb.shape[:2]
    floor_n, floor_d, floor_mask = estimate_scene.fit_floor_plane_ransac(
        est.points_cam, est.normals_cam, est.valid
    )
    spawn_cam = estimate_scene.pick_spawn_point(est.points_cam, floor_mask, floor_n, floor_d)
    cam_pos, cam_target, cam_up, R_c2w = estimate_scene.build_world_camera(floor_n, spawn_cam)

    depth_raw_clean = np.where(est.valid, np.clip(est.depth_raw, 0.1, 48.0), 48.0).astype(np.float32)
    depth_final = scene_geometry.refine_depth_edges(depth_raw_clean, rgb) if refine_edges else depth_raw_clean
    depth_final.tofile(out_dir / "depth.bin")

    # Compute floor plane residual RMSE on floor_mask inliers
    floor_pts = est.points_cam[floor_mask]
    floor_rmse = float(np.sqrt(np.mean((floor_pts @ floor_n + floor_d) ** 2))) if len(floor_pts) else -1.0

    t2 = time.monotonic()
    points_world, normals_world = scene_geometry.camera_to_world(
        est.points_cam, est.normals_cam, spawn_cam, R_c2w
    )
    cloud = scene_geometry.RoomCloud.build(points_world, normals_world, est.valid)
    grid = scene_grid.build_walkable_grid(cloud, cell=scene_geometry.CELL_M)
    grid_json = grid.to_json(ground=cloud.ground)
    grid_ms = (time.monotonic() - t2) * 1000.0

    # Copy bg.png link/file for scene_qc.render_grid_on_image
    local_bg = out_dir / "bg.png"
    if not local_bg.exists():
        local_bg.write_bytes(bg_path.read_bytes())

    scene_cfg = {
        "version": 1,
        "name": out_dir.name,
        "imageWidth": w,
        "imageHeight": h,
        "depthWidth": w,
        "depthHeight": h,
        "fovYDegrees": round(est.fov_y_deg, 3),
        "cameraPosition": [round(float(x), 4) for x in cam_pos],
        "cameraTarget": [round(float(x), 4) for x in cam_target],
        "cameraUp": [round(float(x), 4) for x in cam_up],
        "avatarSpawnPosition": [round(grid.spawn[0], 3), 0.0, round(grid.spawn[1], 3)],
        "avatarSpawnYawRad": 0.0,
        "avatarScale": 1.0,
        "walkBoundsMin": grid_json["boundsMin"],
        "walkBoundsMax": grid_json["boundsMax"],
        "nearClip": 0.05,
        "farClip": 50.0,
        "lightingPreset": "warm_lamp",
        "walkableGrid": grid_json,
    }
    (out_dir / "scene.json").write_text(json.dumps(scene_cfg, indent=2), encoding="utf-8")
    scene_qc.render_qc_overlay(grid, [], out_dir / "qc_topdown.png")
    scene_qc.render_grid_on_image(scene_cfg, local_bg, grid, out_dir / "qc_grid_on_image.png")

    area_m2 = int(grid_json["walkableCount"]) * (scene_geometry.CELL_M ** 2)
    edge_raw = _edge_metrics(depth_raw_clean, rgb)
    edge_fin = _edge_metrics(depth_final, rgb)
    return {
        "backend": est.backend,
        "model": est.model_id,
        "device": est.device_str,
        "refineEdges": refine_edges,
        "loadMs": round(est.load_ms, 1),
        "inferMs": round(est.infer_ms, 1),
        "gridMs": round(grid_ms, 1),
        "fovYDeg": round(est.fov_y_deg, 2),
        "camHeightM": round(float(cam_pos[1]), 3),
        "spawnDistM": round(float(np.linalg.norm(cam_pos)), 3),
        "floorInliers": int(floor_mask.sum()),
        "floorPlaneRmseCm": round(floor_rmse * 100.0, 2),
        "groundSurface": grid_json["groundSurface"],
        "walkableCells": int(grid_json["walkableCount"]),
        "walkableAreaM2": round(area_m2, 2),
        "edgeRaw": edge_raw,
        "edgeFinal": edge_fin,
        "depthRaw": depth_raw_clean,
        "depthFinal": depth_final,
        "gridOverlayPath": out_dir / "qc_grid_on_image.png",
        "topdownPath": out_dir / "qc_topdown.png",
    }


def _pick_foreground_edge_crop(rgb: np.ndarray, depth_dp2: np.ndarray) -> tuple[int, int, int, int]:
    """Finds a 280x280 foreground region with strong depth discontinuity for close-up edge comparison."""
    h, w = depth_dp2.shape
    crop = min(280, h // 2, w // 2)
    d = np.clip(depth_dp2, 0.2, 12.0).astype(np.float32)
    k5 = np.ones((5, 5), np.uint8)
    rel = (cv2.dilate(d, k5) - cv2.erode(d, k5)) / np.maximum(cv2.erode(d, k5), 0.2)
    # Prefer lower-middle foreground objects (chairs, tables, desks)
    score_map = ((rel > 0.12) & (d < 4.5)).astype(np.float32)
    score_map[: int(h * 0.28), :] = 0.0
    score_map[int(h * 0.88) :, :] = 0.0
    integral = cv2.boxFilter(score_map, -1, (crop, crop), normalize=False)
    cy, cx = np.unravel_index(int(np.argmax(integral)), integral.shape)
    x0 = int(np.clip(cx - crop // 2, 0, w - crop))
    y0 = int(np.clip(cy - crop // 2, 0, h - crop))
    return x0, y0, x0 + crop, y0 + crop


def _make_sheet(
    room_name: str,
    rgb: np.ndarray,
    moge: dict,
    dp2: dict,
    out_path: Path,
) -> None:
    """Builds a 2x3 visual comparison sheet with shared depth color scale & zoomed foreground edge crop."""
    # Shared depth color scale (5th..95th percentile of MoGe depth) so colors are directly comparable
    d_lo = max(0.4, float(np.percentile(moge["depthRaw"], 3)))
    d_hi = min(10.0, float(np.percentile(moge["depthRaw"], 96)))

    moge_vis = _colorize_depth(moge["depthRaw"], d_lo, d_hi)
    dp2_vis = _colorize_depth(dp2["depthRaw"], d_lo, d_hi)

    # Also draw crop box on RGB
    x0, y0, x1, y1 = _pick_foreground_edge_crop(rgb, dp2["depthRaw"])
    rgb_box = rgb.copy()
    cv2.rectangle(rgb_box, (x0, y0), (x1, y1), (0, 255, 160), 4)

    # Build side-by-side 3-strip zoom tile: RGB crop | MoGe-2 raw crop | DepthPro2 raw crop
    c_rgb = rgb[y0:y1, x0:x1]
    c_moge = moge_vis[y0:y1, x0:x1]
    c_dp2 = dp2_vis[y0:y1, x0:x1]
    zoom_strip = np.concatenate([c_rgb, c_moge, c_dp2], axis=1)

    moge_grid = np.asarray(Image.open(moge["gridOverlayPath"]).convert("RGB"))
    dp2_grid = np.asarray(Image.open(dp2["gridOverlayPath"]).convert("RGB"))

    tile_w, tile_h = 640, 380
    header_h = 34
    pad = 12
    cols, rows = 3, 2
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * (tile_h + header_h) + (rows + 1) * pad + 42
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(20)
    lbl_font = _load_font(14)

    draw.text(
        (pad, 10),
        f"{room_name}  |  Depth range [{d_lo:.1f}m .. {d_hi:.1f}m]  |  "
        f"MoGe-2 ({moge['inferMs']:.0f}ms, FOV {moge['fovYDeg']}°) vs {dp2['model']} ({dp2['inferMs']:.0f}ms, FOV {dp2['fovYDeg']}°)",
        fill=(240, 244, 252),
        font=title_font,
    )

    tiles = [
        (f"1. Original RGB (green box = edge zoom)", rgb_box),
        (f"2. MoGe-2 RAW depth | flying={moge['edgeRaw']['flyingPixelRatio']:.3f}", moge_vis),
        (f"3. {dp2['model']} RAW depth | flying={dp2['edgeRaw']['flyingPixelRatio']:.3f}", dp2_vis),
        (f"4. Edge Zoom: RGB | MoGe-2 raw | {dp2['model']} raw", zoom_strip),
        (f"5. MoGe-2 walkable ({moge['walkableAreaM2']:.1f}m², H={moge['camHeightM']:.2f}m, RMSE={moge['floorPlaneRmseCm']:.1f}cm)", moge_grid),
        (f"6. {dp2['model']} walkable ({dp2['walkableAreaM2']:.1f}m², H={dp2['camHeightM']:.2f}m, RMSE={dp2['floorPlaneRmseCm']:.1f}cm)", dp2_grid),
    ]

    for idx, (label, arr) in enumerate(tiles):
        r, c = divmod(idx, cols)
        tx = pad + c * (tile_w + pad)
        ty = 42 + pad + r * (tile_h + header_h + pad)
        draw.text((tx + 4, ty + 6), label, fill=(210, 222, 240), font=lbl_font)
        pil = Image.fromarray(arr)
        # Preserve aspect ratio inside tile
        pil.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
        ox = tx + (tile_w - pil.width) // 2
        oy = ty + header_h + (tile_h - pil.height) // 2
        canvas.paste(pil, (ox, oy))

    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MoGe-2 vs Apple Depth Pro 2 on AlicePet rooms")
    parser.add_argument("--dp2-model", default="depthpro2-b",
                        choices=("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"))
    parser.add_argument("--moge-model", default="Ruicheng/moge-2-vits-normal")
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    rooms = [
        ("anime_cafe", repo_root / "scenes/_test/anime_cafe/bg.png"),
        ("anime_livingroom", repo_root / "scenes/_test/anime_livingroom/bg.png"),
        ("anime_bedroom", repo_root / "scenes/_test/anime_bedroom/bg.png"),
        ("demo_room_photo", repo_root / "scenes/demo_room/bg.png"),
    ]
    rooms = [(name, p) for name, p in rooms if p.is_file()]
    out_root = repo_root / "scenes/_test/_compare_dp2" / args.dp2_model
    out_root.mkdir(parents=True, exist_ok=True)

    # Load MoGe-2 once
    from moge.model.v2 import MoGeModel
    import torch

    device = depth_backends._resolve_device(args.device)
    t0 = time.monotonic()
    print(f"[Compare] Loading MoGe-2 ({args.moge_model}) on {device}...", flush=True)
    moge_model = MoGeModel.from_pretrained(args.moge_model).to(device).eval()
    moge_load_ms = (time.monotonic() - t0) * 1000.0

    # Run MoGe-2 across all rooms first, then free MPS memory before loading Depth Pro 2
    moge_results: dict[str, tuple[np.ndarray, depth_backends.DepthEstimationResult]] = {}
    for name, bg_path in rooms:
        rgb = np.asarray(Image.open(bg_path).convert("RGB"), dtype=np.uint8)
        img_tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
        t1 = time.monotonic()
        with torch.no_grad():
            output = moge_model.infer(img_tensor, use_fp16=False)
        if device.type == "mps":
            torch.mps.synchronize()
        infer_ms = (time.monotonic() - t1) * 1000.0

        points_cv = output["points"].detach().cpu().numpy().astype(np.float64)
        depth_raw = output["depth"].detach().cpu().numpy().astype(np.float32)
        mask = output["mask"].detach().cpu().numpy().astype(bool)
        intrinsics = output["intrinsics"].detach().cpu().numpy().astype(np.float64)
        normals_cv = output["normal"].detach().cpu().numpy().astype(np.float64)
        fy = float(intrinsics[1, 1])
        fov_y_deg = float(np.clip(np.degrees(2.0 * math.atan(0.5 / max(fy, 1e-4))), 20.0, 90.0))
        points_cam = np.stack([points_cv[..., 0], -points_cv[..., 1], -points_cv[..., 2]], axis=-1)
        normals_cam = np.stack([normals_cv[..., 0], -normals_cv[..., 1], -normals_cv[..., 2]], axis=-1)
        nz = normals_cam[mask, 1]
        nz = nz[nz != 0]
        if len(nz) > 0 and float(np.median(nz)) < -0.5:
            normals_cam = -normals_cam
        valid = mask & np.isfinite(depth_raw) & (depth_raw > 0.1) & (depth_raw < 49.0)
        moge_results[name] = (
            rgb,
            depth_backends.DepthEstimationResult(
                depth_raw=depth_raw,
                points_cam=points_cam,
                normals_cam=normals_cam,
                valid=valid,
                fov_y_deg=fov_y_deg,
                load_ms=moge_load_ms,
                infer_ms=infer_ms,
                device_str=str(device),
                backend="moge2",
                model_id=args.moge_model,
            ),
        )
        print(f"[Compare/MoGe-2] {name}: infer={infer_ms:.0f}ms fovY={fov_y_deg:.1f}°", flush=True)

    del moge_model
    if device.type == "mps":
        torch.mps.empty_cache()

    # Now load Depth Pro 2 once and run across all rooms
    cached_dp2 = None
    summary = {}
    for name, bg_path in rooms:
        rgb, moge_est = moge_results[name]
        dp2_est, cached_dp2 = depth_backends.infer_depthpro2(
            rgb, model_id=args.dp2_model, device_arg=args.device, cached_model=cached_dp2
        )
        print(f"[Compare/DepthPro2] {name}: infer={dp2_est.infer_ms:.0f}ms fovY={dp2_est.fov_y_deg:.1f}°", flush=True)

        room_dir = out_root / name
        moge_info = _run_pipeline(moge_est, rgb, bg_path, room_dir / "moge2", refine_edges=True)
        dp2_info = _run_pipeline(dp2_est, rgb, bg_path, room_dir / "depthpro2_raw", refine_edges=False)

        _make_sheet(name, rgb, moge_info, dp2_info, room_dir / "compare_sheet.png")

        summary[name] = {
            "imageSize": [int(rgb.shape[1]), int(rgb.shape[0])],
            "moge2": {k: v for k, v in moge_info.items() if k not in ("depthRaw", "depthFinal", "gridOverlayPath", "topdownPath")},
            "depthpro2": {k: v for k, v in dp2_info.items() if k not in ("depthRaw", "depthFinal", "gridOverlayPath", "topdownPath")},
        }

    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Compare] Done! Summary -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
