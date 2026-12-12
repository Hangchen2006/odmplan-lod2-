# -*- coding: utf-8 -*-
"""两种检门方法共用的落盘/画图工具（只依赖 cv2 + numpy + json）。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def load_walls(ortho_dir: Path) -> dict:
    p = Path(ortho_dir) / "walls.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def to_pixels_meta(wall: dict) -> tuple:
    """返回 (px_per_m, ground_y, eaves_y, u_offset_m)。"""
    sc = float(wall.get("scale_px_per_m", 0) or 0)
    return (sc, float(wall.get("ground_y", 0) or 0),
            float(wall.get("eaves_y", 0) or 0),
            float(wall.get("u_offset_m", 0) or 0))


def box_to_wall_coords(box, scale: float, eaves: float, u_offset: float = 0.0):
    """像素框 -> 墙面米制 (u_center, y_center_abs, w, h)。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    u = 0.5 * (x1 + x2) / scale + float(u_offset)
    y = eaves - 0.5 * (y1 + y2) / scale
    return [round(u, 3), round(y, 3), round((x2 - x1) / scale, 3),
            round((y2 - y1) / scale, 3)]


def draw_detections(img: np.ndarray, dets: list, color=(0, 255, 0),
                    label_prefix: str = "") -> np.ndarray:
    out = img.copy()
    lw = max(2, int(round(out.shape[1] / 260)))
    for d in dets:
        poly = d.get("polygon_px")
        if poly:
            pts = np.array(poly, np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], True, color, lw)
        x1, y1, x2, y2 = [int(round(v)) for v in d["box_px"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, lw)
        txt = "%s%.2f" % (label_prefix, float(d["score"]))
        ty = max(14, y1 - 6)
        cv2.putText(out, txt, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.45, out.shape[1] / 1400), color, lw, cv2.LINE_AA)
    return out


def dump_json(path: Path, doc: dict) -> None:
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                          encoding="utf-8")


def invalid_ratio(mask, box) -> float:
    """框内无效像素占比；mask 为 None 时返回 0。"""
    if mask is None:
        return 0.0
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(0, min(x2, w - 1)), max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return 1.0
    sub = mask[y1:y2 + 1, x1:x2 + 1]
    return float(np.mean(sub == 0)) if sub.size else 1.0


def collect_wall(ortho_dir: Path, name: str, walls: dict) -> dict:
    for w in (walls.get("walls") or []):
        if w.get("file") == name:
            return w
    return {}
