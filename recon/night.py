# -*- coding: utf-8 -*-
"""夜间影像预处理：去噪/去模糊/CLAHE + 自适应 mask，保留 EXIF GPS/焦距。

生成目录结构（供 COLMAP / OpenMVS 共用）：
  night_images/<原文件名>.jpeg
  masks/<原文件名>.png            COLMAP
  masks/<原文件名>.mask.png       OpenMVS

加速策略：缩到工作长边再增强、线程池并行、按 mtime+参数哈希缓存。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _param_hash(deblur: bool, mask: bool, max_side: int) -> str:
    # v3：放宽过曝膨胀/阈值（AB：enhance+mask 曾导致注册率 15/23）
    raw = f"v3|deblur={int(deblur)}|mask={int(mask)}|max_side={int(max_side)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _auto_mask(bgr: np.ndarray, soft: bool = False) -> tuple[np.ndarray, dict]:
    """白=使用，黑=忽略。过曝/天空阈值随亮度分位数自适应。

    soft=True：与增强联用时降低屏蔽强度，避免弱纹理夜间丢掉可匹配区域
    （夜景 AB：deblur+mask 注册 65%，单独 deblur/mask 均为 100%）。
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = np.full((h, w), 255, np.uint8)

    p50 = float(np.percentile(gray, 50))
    p95 = float(np.percentile(gray, 95))
    p99 = float(np.percentile(gray, 99))
    # 亮场景抬高过曝阈，暗场景略降；天空暗阈随中位亮度微调
    # soft：更高过曝阈 + 更严天空阈（少抠），减小膨胀
    lo = 242 if soft else 230
    over_thr = int(np.clip(max(248 if soft else 240, p99 - (2 if soft else 5),
                               p95 + (12 if soft else 8)), lo, 253))
    sky_thr = int(np.clip((8 if soft else 12) + 0.12 * p50, 8 if soft else 10,
                          22 if soft else 28))

    over = ((gray >= over_thr).astype(np.uint8) * 255)
    k = 5 if soft else 9
    iters = 1 if soft else 2
    over = cv2.dilate(over, np.ones((k, k), np.uint8), iterations=iters)
    mask[over > 0] = 0
    overexpose_ratio = float((over > 0).mean())

    top_zone = int(h * (0.45 if soft else 0.55))
    dark = ((gray[:top_zone] < sky_thr).astype(np.uint8) * 255)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    sky_px = 0
    min_area = h * w * (0.004 if soft else 0.002)
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < min_area:
            continue
        if y <= 2 or y + hh >= top_zone - 2:
            sel = labels == i
            mask[:top_zone][sel] = 0
            sky_px += int(sel.sum())

    mask[:2, :] = 0
    mask[-2:, :] = 0
    mask[:, :2] = 0
    mask[:, -2:] = 0
    keep = float((mask > 0).mean())
    meta = {
        "over_thr": over_thr,
        "sky_thr": sky_thr,
        "overexpose_ratio": round(overexpose_ratio, 4),
        "sky_ratio": round(sky_px / float(h * w), 4),
        "mask_keep_ratio": round(keep, 4),
        "p50": round(p50, 1),
        "p95": round(p95, 1),
        "p99": round(p99, 1),
        "soft": bool(soft),
    }
    return mask, meta


def _enhance(bgr: np.ndarray, deblur: bool, max_side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    side = max(h, w)
    if max_side > 0 and side > max_side:
        scale = max_side / float(side)
        bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    if deblur:
        # 缩图后可用更小搜索窗；避免捏造结构
        h2, w2 = bgr.shape[:2]
        h_win = 5 if max(h2, w2) <= 1600 else 7
        bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 3, 3, h_win, h_win * 3)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        bgr = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(bgr, (0, 0), 1.2)
        bgr = cv2.addWeighted(bgr, 1.45, blur, -0.45, 0)
    return bgr


def _cache_valid(src: Path, dst: Path, mask_paths: list[Path],
                 want_mask: bool, stamp: dict) -> bool:
    """缓存命中条件：输出齐全，且 stamp 与**源文件** size/mtime 一致。"""
    if not dst.is_file():
        return False
    if want_mask and not all(p.is_file() for p in mask_paths):
        return False
    try:
        st = src.stat()
        if abs(float(st.st_mtime) - float(stamp.get("mtime", -1))) > 0.5:
            return False
        if int(stamp.get("size", -1)) != int(st.st_size):
            return False
    except OSError:
        return False
    return True


def _process_one(src: Path, img_dir: Path, mask_dir: Path, deblur: bool,
                 do_mask: bool, max_side: int, use_cache: bool,
                 cache_entry: dict | None) -> dict:
    src = Path(src)
    dst = img_dir / src.name
    mask_names = (f"{src.name}.png", f"{src.stem}.png", f"{src.name}.mask.png")
    mask_paths = [mask_dir / n for n in mask_names]
    if use_cache and cache_entry and _cache_valid(
            src, dst, mask_paths, do_mask, cache_entry):
        return {
            "file": src.name,
            "cached": True,
            "mask_keep_ratio": float(cache_entry.get("mask_keep_ratio", 1.0)),
            "overexpose_ratio": float(cache_entry.get("overexpose_ratio", 0.0)),
            "mtime": float(cache_entry.get("mtime", src.stat().st_mtime)),
            "size": int(cache_entry.get("size", src.stat().st_size)),
        }

    with Image.open(src) as im:
        exif = im.getexif()
        exif_bytes = exif.tobytes()
        rgb = np.asarray(im.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    enh = _enhance(bgr, deblur, max_side=max_side)
    out_img = Image.fromarray(cv2.cvtColor(enh, cv2.COLOR_BGR2RGB))
    out_img.save(dst, quality=92, exif=exif_bytes)

    keep = 1.0
    over_ratio = 0.0
    mask_meta = {}
    if do_mask:
        # 与增强联用时用 soft mask，避免 AB 中注册率崩塌
        m, mask_meta = _auto_mask(enh, soft=bool(deblur))
        mask_img = Image.fromarray(m)
        for p in mask_paths:
            mask_img.save(p)
        keep = float(mask_meta.get("mask_keep_ratio", (m > 0).mean()))
        over_ratio = float(mask_meta.get("overexpose_ratio", 0.0))

    st = src.stat()
    return {
        "file": src.name,
        "cached": False,
        "mask_keep_ratio": round(keep, 4),
        "overexpose_ratio": round(over_ratio, 4),
        "mtime": float(st.st_mtime),
        "size": int(st.st_size),
        "mask_meta": mask_meta,
    }


def prepare_texture_workspace(undistorted: Path, settings, log=None) -> Path:
    """为 mesh_texturer 准备工作区：过曝严重的视图压暗，减轻灯晕渗色。

    返回可供 ``--workspace_path`` 使用的目录（可能是原 undistorted，或旁路副本）。
    """
    undistorted = Path(undistorted)
    if not bool(getattr(settings, "night_mode", False)):
        return undistorted
    thr = float(getattr(settings, "texture_overexpose_skip", 0.35) or 0.35)
    runtime = getattr(settings, "_night_runtime", None) or {}
    files_meta = {}
    for row in runtime.get("files") or []:
        if isinstance(row, dict) and row.get("file"):
            files_meta[str(row["file"])] = row
    # 也接受 file_mask_meta
    for name, mm in (runtime.get("file_mask_meta") or {}).items():
        if name not in files_meta:
            files_meta[name] = {"file": name, **(mm or {})}
    hot = []
    for name, row in files_meta.items():
        try:
            oe = float(row.get("overexpose_ratio", 0.0) or 0.0)
        except Exception:
            oe = 0.0
        if oe >= thr:
            hot.append((name, oe))
    if not hot:
        if log:
            log("夜间纹理：无过曝超阈视图，使用原始去畸变影像")
        return undistorted

    out = undistorted.parent / "undistorted_tex_night"
    img_src = undistorted / "images"
    if not img_src.is_dir():
        # 某些 COLMAP 布局把影像直接放在 undistorted 根下
        img_src = undistorted
    img_dst = out / "images"
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    # 复用 sparse 等非影像内容（硬链/复制）
    for child in undistorted.iterdir():
        if child.name.lower() == "images":
            continue
        dst = out / child.name
        try:
            if child.is_dir():
                shutil.copytree(child, dst, dirs_exist_ok=True)
            else:
                try:
                    os.link(child, dst)
                except Exception:
                    shutil.copy2(child, dst)
        except Exception:
            pass
    img_dst.mkdir(parents=True, exist_ok=True)
    hot_map = {n: oe for n, oe in hot}
    n_dim = 0
    for src in sorted(img_src.iterdir()):
        if not src.is_file():
            continue
        dst = img_dst / src.name
        if src.name in hot_map or Path(src.name).name in hot_map:
            try:
                with Image.open(src) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                # 压暗并轻微模糊，降低灯晕被选为纹理源的概率
                arr = (arr * 0.08).clip(0, 255).astype(np.uint8)
                Image.fromarray(arr).save(dst, quality=90)
                n_dim += 1
                continue
            except Exception:
                pass
        try:
            os.link(src, dst)
        except Exception:
            shutil.copy2(src, dst)
    if log:
        log(f"夜间纹理：压暗 {n_dim} 张过曝视图（阈={thr:.0%}）→ {out}")
    return out


def prepare(src_dir: Path, out_dir: Path, files: list[Path],
            deblur: bool = True, mask: bool = True, log=None,
            progress=None, max_side: int = 1600, workers: int = 4,
            use_cache: bool = True) -> dict:
    """生成夜间增强影像与 mask；返回 images_dir / mask_dir / 统计。"""
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    max_side = int(max(640, max_side or 1600))
    workers = int(max(1, min(16, workers or 4)))
    ph = _param_hash(deblur, mask, max_side)
    cache_path = out_dir / f"night_cache_{ph}.json"
    cache_map: dict[str, dict] = {}
    if use_cache and cache_path.is_file():
        try:
            prev = json.loads(cache_path.read_text(encoding="utf-8"))
            for row in prev.get("files") or []:
                if isinstance(row, dict) and row.get("file"):
                    cache_map[str(row["file"])] = row
        except Exception:
            cache_map = {}

    t0 = time.time()
    stats: list[dict] = []
    n = max(1, len(files))
    done = 0

    def _on_done(row: dict):
        nonlocal done
        stats.append(row)
        done += 1
        if progress:
            progress(done / n, f"夜间增强 {done}/{n}：{row.get('file', '')}")

    if workers <= 1 or len(files) <= 1:
        for p in files:
            row = _process_one(
                p, img_dir, mask_dir, deblur, mask, max_side, use_cache,
                cache_map.get(Path(p).name))
            _on_done(row)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    _process_one, p, img_dir, mask_dir, deblur, mask,
                    max_side, use_cache, cache_map.get(Path(p).name)
                ): p for p in files
            }
            for fut in as_completed(futs):
                _on_done(fut.result())

    # 稳定顺序，便于复现
    order = {Path(p).name: i for i, p in enumerate(files)}
    stats.sort(key=lambda r: order.get(r.get("file", ""), 10**9))

    keeps = [float(r.get("mask_keep_ratio", 1.0)) for r in stats] or [1.0]
    mean_keep = float(np.mean(keeps))
    n_cached = sum(1 for r in stats if r.get("cached"))
    elapsed = time.time() - t0

    meta = {
        "source": str(src_dir),
        "images": str(img_dir),
        "masks": str(mask_dir) if mask else "",
        "count": len(files),
        "deblur": bool(deblur),
        "mask": bool(mask),
        "max_side": max_side,
        "workers": workers,
        "cache": bool(use_cache),
        "param_hash": ph,
        "elapsed_sec": round(elapsed, 2),
        "cached_count": n_cached,
        "mean_mask_keep_ratio": round(mean_keep, 4),
        "files": [{k: v for k, v in r.items() if k != "mask_meta"} for r in stats],
        "file_mask_meta": {
            r["file"]: r.get("mask_meta") or {}
            for r in stats if r.get("mask_meta")
        },
    }
    (out_dir / "night_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        cache_path.write_text(
            json.dumps({"param_hash": ph, "files": meta["files"]},
                       ensure_ascii=False, indent=2),
            encoding="utf-8")
    except Exception:
        pass

    has_masks = any(mask_dir.glob("*.png"))
    if mask and not has_masks and log:
        log("夜间 mask 写入失败，自动禁用 mask（避免 COLMAP 读不到 mask）")
    if mask and mean_keep < 0.55 and log:
        log(f"夜间 mask 保有率偏低 mean={mean_keep:.2%}，暗立面可能被过度屏蔽；"
            f"可关 mask 仅保留增强+先验")
    if log:
        log(f"夜间增强：{len(files)} 张（缓存命中 {n_cached}），"
            f"长边≤{max_side}，workers={workers}，去模糊={deblur}，"
            f"mask={mask and has_masks}，mean_keep={mean_keep:.2%}，"
            f"{elapsed:.1f}s → {img_dir}")
    return {
        "images_dir": img_dir,
        "mask_dir": mask_dir if (mask and has_masks) else None,
        "meta": meta,
        "count": len(files),
        "elapsed_sec": elapsed,
        "mean_mask_keep_ratio": mean_keep,
    }
