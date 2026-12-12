# -*- coding: utf-8 -*-
"""立面整流探针：从已有 LOD2 网格里挑出竖墙矩形，把照片反投影到墙面上，
输出每面墙的正立面图（可再交给 win_det_heatmaps 检窗）。

只读已有成果，不写新的建模目录；输出到 --out 指定目录（默认 output/_annotate/rectify_*）。

用法：
  python tools/facade_rectify_probe.py \
      --viewer output/医务室整区_geomv36_20261130_200456/viewer_data.npz \
      --cameras output/医务室整区_densev3_20261126_195535/dense_cameras.json \
      --images "三维建模/校医院/鏒..." \
      --out output/_annotate/rectify_probe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _wall_rects(V: np.ndarray, T: np.ndarray, min_area: float = 6.0):
    """把竖直三角形按平面聚类，返回 [(a, b, ground_y, eaves_y), ...]（世界坐标）。"""
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    n = n[ok] / ln[ok, None]
    tri = tri[ok]
    area = 0.5 * ln[ok]
    vert = np.abs(n[:, 1]) < 0.15
    tri, n, area = tri[vert], n[vert], area[vert]
    if not len(tri):
        return []
    # 法向取水平方向、朝外唯一化
    nh = n.copy()
    nh[:, 1] = 0.0
    nn = np.linalg.norm(nh, axis=1)
    keep = nn > 0.5
    tri, nh, area = tri[keep], nh[keep] / nn[keep, None], area[keep]
    off = np.einsum('ij,ij->i', nh, tri[:, 0])
    ang = np.degrees(np.arctan2(nh[:, 2], nh[:, 0]))

    used = np.zeros(len(tri), bool)
    rects = []
    order = np.argsort(-area)
    for i in order:
        if used[i]:
            continue
        m = (~used) & (np.abs(((ang - ang[i] + 90) % 180) - 90) < 4.0) \
            & (np.abs(off - off[i]) < 0.35)
        if not m.any():
            continue
        used |= m
        if float(area[m].sum()) < min_area:
            continue
        ex = np.array([-nh[i][2], 0.0, nh[i][0]])
        pts = tri[m].reshape(-1, 3)
        u = pts @ ex
        y = pts[:, 1]
        u0, u1 = float(u.min()), float(u.max())
        y0, y1 = float(y.min()), float(y.max())
        if (u1 - u0) < 2.0 or (y1 - y0) < 2.0:
            continue
        c = off[i]
        a = ex * u0 + nh[i] * c
        b = ex * u1 + nh[i] * c
        rects.append((np.array([a[0], a[2]]), np.array([b[0], b[2]]), y0, y1,
                      float(area[m].sum())))
    rects.sort(key=lambda r: -r[4])
    return rects


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--viewer', required=True)
    ap.add_argument('--cameras', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--out', default=r'output/_annotate/rectify_probe')
    ap.add_argument('--px-per-m', type=float, default=28.0)
    ap.add_argument('--max-walls', type=int, default=8)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from recon.photo_windows import rectify_wall

    img_dir = Path(args.images)
    if not img_dir.exists():
        # 相机名与目录名可能来自不同编码：在上层目录里找真正装了影像的那个
        par = img_dir if img_dir.is_dir() else img_dir.parent
        cands = [d for d in par.iterdir()
                 if d.is_dir() and any(d.glob('*.JPG'))] if par.exists() else []
        if not cands:
            print('找不到影像目录:', args.images)
            return -1
        img_dir = cands[0]
    print('images =', img_dir.name)

    d = np.load(args.viewer)
    V = np.asarray(d['mesh_vertices'], np.float64)
    T = np.asarray(d['mesh_triangles'], np.int64)
    cams = json.loads(Path(args.cameras).read_text(encoding='utf-8'))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rects = _wall_rects(V, T)[:args.max_walls]
    print(f'walls={len(rects)}')
    tiles = []
    for i, (a, b, y0, y1, ar) in enumerate(rects):
        fr = rectify_wall(cams, img_dir, a, b, y0, y1,
                          px_per_m=args.px_per_m)
        if fr is None:
            print(f'  [{i}] L={np.linalg.norm(b-a):.1f} skip (coverage)')
            continue
        print(f'  [{i}] L={fr["length"]:.1f} H={fr["height"]:.1f} '
              f'cover={fr["coverage"]:.0%} src={len(fr["src"])} area={ar:.0f}')
        cv2.imwrite(str(out / f'rect_{i}.jpg'), fr['image'])
        im = fr['image']
        h, w = im.shape[:2]
        s = 760.0 / max(w, 1)
        t = cv2.resize(im, (int(w * s), int(h * s)))
        canvas = np.full((t.shape[0] + 26, 760, 3), 30, np.uint8)
        canvas[26:26 + t.shape[0], :t.shape[1]] = t
        cv2.putText(canvas, f'#{i} L={fr["length"]:.1f}m H={fr["height"]:.1f}m '
                            f'cov={fr["coverage"]:.0%}', (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        tiles.append(canvas)
    if tiles:
        sheet = np.vstack(tiles)
        cv2.imwrite(str(out / 'sheet.jpg'), sheet)
        print('sheet ->', out / 'sheet.jpg')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
