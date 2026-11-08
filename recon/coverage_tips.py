# -*- coding: utf-8 -*-
"""根据正射空洞与航向覆盖缺口，生成补飞建议（JSON + GeoJSON）。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .b3dm import ecef_from_geodetic, enu_basis
from .dji import coverage_by_yaw


def _enu_to_llh(east: float, north: float, up: float, origin: dict) -> dict:
    lat0 = float(origin["lat"]); lon0 = float(origin["lon"]); alt0 = float(origin["alt"])
    oe = ecef_from_geodetic(lat0, lon0, alt0)
    east_b, north_b, up_b = enu_basis(lat0, lon0)
    ecef = oe + east * east_b + north * north_b + up * up_b
    # 简易 ECEF → geodetic（WGS84）
    x, y, z = float(ecef[0]), float(ecef[1]), float(ecef[2])
    a = 6378137.0
    e2 = 6.69437999014e-3
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - e2))
    for _ in range(6):
        n = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
        lat = math.atan2(z + e2 * n * math.sin(lat), p)
    n = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    alt = p / max(1e-9, math.cos(lat)) - n
    return {"lat": math.degrees(lat), "lon": math.degrees(lon), "alt": alt}


def _hole_clusters(valid: np.ndarray, x_lo: float, y_hi: float, res: float,
                   min_cells: int = 40, max_clusters: int = 8) -> list[dict]:
    """在正射空洞 mask 上找连通簇（4-邻域）。"""
    from collections import deque

    hole = ~np.asarray(valid, bool)
    H, W = hole.shape
    seen = np.zeros_like(hole, dtype=bool)
    clusters = []
    for r in range(H):
        for c in range(W):
            if not hole[r, c] or seen[r, c]:
                continue
            q = deque([(r, c)])
            seen[r, c] = True
            cells = []
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < H and 0 <= nc < W and hole[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        q.append((nr, nc))
            if len(cells) < min_cells:
                continue
            rr = np.array([p[0] for p in cells], np.float64)
            cc = np.array([p[1] for p in cells], np.float64)
            area_m2 = float(len(cells)) * float(res) * float(res)
            east = float((cc.mean() + 0.5) * res + x_lo)
            north = float(y_hi - (rr.mean() + 0.5) * res)
            clusters.append({
                "cells": int(len(cells)),
                "area_m2": round(area_m2, 1),
                "east": round(east, 2),
                "north": round(north, 2),
            })
    clusters.sort(key=lambda x: x["area_m2"], reverse=True)
    return clusters[:max_clusters]


def build_suggestions(ortho=None, sfm=None, selected_meta: list | None = None,
                      settings=None, max_tips: int = 6) -> dict:
    """综合空洞簇与 yaw 弱扇区，生成补飞建议。"""
    tips = []
    origin = ((getattr(sfm, "geo", None) or {}).get("origin")
              if sfm is not None else None) or {}
    clusters = []
    if ortho is not None and getattr(ortho, "bounds", None):
        bounds = ortho.bounds or {}
        # 从预览推不了 mask；若有 valid 栅格路径则更好。此处用 bounds 里的
        # valid_ratio + 航向弱扇区为主；有 color_valid 缓存则用。
        valid = getattr(ortho, "_valid_mask", None)
        if valid is None and hasattr(ortho, "image_path"):
            # 尝试从 GeoTIFF alpha / nodata 推断
            try:
                import tifffile
                arr = tifffile.imread(str(ortho.image_path))
                if arr.ndim == 3 and arr.shape[2] >= 4:
                    valid = arr[:, :, 3] > 0
                elif arr.ndim == 3:
                    valid = np.any(arr[:, :, :3] > 0, axis=2)
            except Exception:
                valid = None
        if valid is not None:
            res = float(getattr(ortho, "resolution_m", 0)
                        or bounds.get("resolution_m") or 0.1)
            x_lo = float(bounds.get("east_min", 0.0))
            y_hi = float(bounds.get("north_max", 0.0))
            clusters = _hole_clusters(valid, x_lo, y_hi, res)

    yaw = coverage_by_yaw(selected_meta or [], bins=8, oblique_only=True)
    weak = list(yaw.get("weak") or [])

    for i, cl in enumerate(clusters):
        llh = None
        if origin.get("lat") is not None:
            try:
                llh = _enu_to_llh(cl["east"], cl["north"], 0.0, origin)
            except Exception:
                llh = None
        # 按簇位置相对场景，推荐朝向缺口扇区；无弱扇区则建议补 45° 倾斜环飞
        suggest_yaw = weak[i % len(weak)] if weak else None
        tip = {
            "id": f"hole_{i + 1}",
            "kind": "mesh_or_ortho_hole",
            "priority": i + 1,
            "area_m2": cl["area_m2"],
            "enu": {"east": cl["east"], "north": cl["north"]},
            "wgs84": llh,
            "suggest_gimbal_pitch_deg": -45.0,
            "suggest_yaw_bin": suggest_yaw,
            "message": (
                f"空洞约 {cl['area_m2']:.0f} m²"
                + (f"，建议补倾斜带（航向扇区 {suggest_yaw}）"
                   if suggest_yaw else "，建议补 45° 倾斜绕飞")
            ),
        }
        tips.append(tip)

    if weak and not tips:
        for j, yb in enumerate(weak[:max_tips]):
            tips.append({
                "id": f"yaw_{j + 1}",
                "kind": "yaw_coverage_gap",
                "priority": j + 1,
                "area_m2": None,
                "enu": None,
                "wgs84": None,
                "suggest_gimbal_pitch_deg": -45.0,
                "suggest_yaw_bin": yb,
                "message": f"倾斜航向扇区 {yb} 覆盖弱，建议补飞该方向立面",
            })
    elif weak:
        # 附加纯航向缺口（不与空洞重复）
        used = {t.get("suggest_yaw_bin") for t in tips}
        for yb in weak:
            if yb in used:
                continue
            tips.append({
                "id": f"yaw_{yb}",
                "kind": "yaw_coverage_gap",
                "priority": len(tips) + 1,
                "area_m2": None,
                "enu": None,
                "wgs84": None,
                "suggest_gimbal_pitch_deg": -45.0,
                "suggest_yaw_bin": yb,
                "message": f"倾斜航向扇区 {yb} 覆盖弱，建议补飞该方向立面",
            })
            if len(tips) >= max_tips:
                break

    tips = tips[:max_tips]
    return {
        "count": len(tips),
        "yaw_coverage": yaw,
        "hole_clusters": len(clusters),
        "suggestions": tips,
    }


def write_suggestions(tree, payload: dict, ortho=None, sfm=None,
                      selected_meta: list | None = None, settings=None,
                      log=None) -> dict:
    """写入 odm_report/refill_suggestions.json + .geojson，并回填 payload。"""
    report_dir = Path(tree.odm_report)
    report_dir.mkdir(parents=True, exist_ok=True)
    meta = selected_meta
    if meta is None:
        # 尝试从 payload / shots 恢复有限信息
        meta = []
    data = build_suggestions(ortho=ortho, sfm=sfm, selected_meta=meta,
                             settings=settings)
    json_path = report_dir / "refill_suggestions.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    features = []
    for tip in data.get("suggestions") or []:
        wgs = tip.get("wgs84")
        if not wgs:
            continue
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [wgs["lon"], wgs["lat"], wgs.get("alt") or 0.0],
            },
            "properties": {
                "id": tip.get("id"),
                "kind": tip.get("kind"),
                "priority": tip.get("priority"),
                "area_m2": tip.get("area_m2"),
                "suggest_gimbal_pitch_deg": tip.get("suggest_gimbal_pitch_deg"),
                "suggest_yaw_bin": tip.get("suggest_yaw_bin"),
                "message": tip.get("message"),
            },
        })
    geojson = {"type": "FeatureCollection", "features": features}
    geo_path = report_dir / "refill_suggestions.geojson"
    geo_path.write_text(json.dumps(geojson, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    if log:
        n = int(data.get("count") or 0)
        if n:
            log(f"补飞建议 {n} 条 → odm_report/refill_suggestions.json")
            for tip in (data.get("suggestions") or [])[:3]:
                log(f"  · {tip.get('message')}")
        else:
            log("补飞建议：未发现明显空洞/航向缺口")
    return data
