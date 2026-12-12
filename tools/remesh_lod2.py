# -*- coding: utf-8 -*-
"""只重网格、不跑空三/稠密：调用默认 lod_buildings.run_mesh + pipeline.write_viewer_data。

用法（在仓库根目录）：
  python tools/remesh_lod2.py --cloud <dense.npz> --source-run <已有成果目录> \\
      --name-prefix 医务室整区_geomv21

默认 output_root 取自源成果 report / 项目 D:\\odmplan_lod2\\output，不会改配置里的 output_root。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np


FORBIDDEN_NAMES = {
    "医务室整区_geomv20",
    "医务室整区_geomv20_20261122_200343",
    "医务室整区_geomv19",
    "医务室整区_geomv19_20261122_191856",
    "医务室整区_geomv18",
    "医务室整区_geomv18_20261122_144233",
    "医务室整区_geomv17",
    "医务室整区_geomv17_20261122_131842",
    "医务室整区_geomv17_20261122_130911",
    "医务室整区_geomv17_20261122_131508",
    "医务室整区_geomv16",
    "医务室整区_geomv16_20261122_112702",
    "医务室整区_geomv16_20261122_111640",
    "医务室整区_geomv16_20261122_112226",
    "医务室整区_geomv15_20261121_174343",
    "医务室整区_geomv14_20261121_154441",
    "医务室整区_geomv13_20261121_141841",
    "医务室整区_20261119_215143",
    "鏃犱汉鏈洪_琛屾暟鎹甠11_15_20261119_215143",
    "医务室整区_redense_20261121_133338",
    "roof_evidence_20261121_1532",
    "医务室整区_ortho_20261120_094559",
    "医务室整区_ortho_20261120_094131",
    "医务室整区_ortho_20261120_094507",
    "医务室整区_geom_20261120_101418",
    "医务室整区_stdcolor_20261120_110153",
    "医务室整区_stdcolor_20261120_225034",
}


def _log(msg: str, log_path: Path | None = None) -> None:
    s = str(msg)
    print(s, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(s + "\n")


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _find_photo_dir(source_run: Path, report: dict, root: Path) -> Path | None:
    cand = (report.get("settings") or {}).get("image_dir") or report.get("source")
    if cand and Path(cand).is_dir():
        return Path(cand)
    parent = root / "三维建模" / "校医院"
    if parent.is_dir():
        for p in parent.iterdir():
            if p.is_dir() and p.name != "__MACOSX":
                jpgs = list(p.glob("*.JPG")) + list(p.glob("*.jpg"))
                if len(jpgs) >= 10:
                    return p
    return None


def remesh_lod2(cloud: Path, source_run: Path, output_root: Path,
                name_prefix: str, colors_cloud: Path | None = None,
                log_path: Path | None = None,
                cuts: list | None = None,
                driveway: bool = False,
                footprint: str = "",
                detect_windows: bool = False,
                windows_from_photo: bool = False,
                doors_from_photo: bool = False,
                door_debug_dir: str = "",
                door_skip_edges: str = "",
                door_extra: list | None = None,
                window_score: float = 0.5,
                window_debug_dir: str = "",
                primary_roof: bool = False,
                adjacent_roof: bool = False) -> Path:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from recon.config import DenseResult, Settings
    from recon import lod_buildings as lod
    from recon.pipeline import write_viewer_data
    from recon.meshing import ensure_vertex_normals

    cloud = Path(cloud)
    source_run = Path(source_run)
    output_root = Path(output_root)
    if not cloud.exists():
        raise FileNotFoundError(f"点云不存在：{cloud}")
    if output_root.name in FORBIDDEN_NAMES:
        raise RuntimeError(f"拒绝写入受保护目录：{output_root}")

    data = np.load(cloud, allow_pickle=True)
    pts = np.asarray(data["points"], np.float64)
    if "colors" in data.files:
        cols = np.asarray(data["colors"], np.uint8)
    else:
        cols = np.full((len(pts), 3), 160, np.uint8)
    data.close()

    site_cols = cols
    if colors_cloud is not None and Path(colors_cloud).exists():
        d2 = np.load(colors_cloud, allow_pickle=True)
        if "colors" in d2.files and len(d2["points"]) == len(pts):
            site_cols = np.asarray(d2["colors"], np.uint8)
            _log(f"site colors from {colors_cloud}", log_path)
        d2.close()

    report0 = _load_json(source_run / "report.json")
    cameras = []
    cams_path = source_run / "openmvs" / "dense_cameras.json"
    if not cams_path.exists():
        # run_mvs 会把 dense_cameras.json 写在成果根目录，不在 openmvs/ 下
        _alt = source_run / "dense_cameras.json"
        if _alt.exists():
            cams_path = _alt
    if cams_path.exists():
        cameras = json.loads(cams_path.read_text(encoding="utf-8"))
    sfm_up = [0.0, 0.0, 1.0]
    sfm_meta = _load_json(source_run / "opensfm" / "sfm_summary.json")
    if sfm_meta.get("up_vector"):
        sfm_up = [float(x) for x in sfm_meta["up_vector"]]

    photo_dir = _find_photo_dir(source_run, report0, root) or root
    _log(f"cloud={cloud} points={len(pts)} source={source_run}", log_path)
    _log(f"cameras={len(cameras)} up={sfm_up} photos={photo_dir}", log_path)

    class S:
        pass
    sfm = S()
    sfm.up_vector = sfm_up
    sfm.cameras = cameras
    sfm.image_dir = photo_dir
    sfm.sparse_dir = source_run / "opensfm" / "sparse" / "0"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = output_root / f"{name_prefix}_{stamp}"
    if out_dir.name in FORBIDDEN_NAMES or any(
            out_dir.name.startswith(n) and n in FORBIDDEN_NAMES
            for n in FORBIDDEN_NAMES):
        raise RuntimeError(f"拒绝覆盖受保护目录：{out_dir}")
    # 精确名字保护：不得把成果写进已有禁写目录
    if out_dir.exists() and out_dir.name in FORBIDDEN_NAMES:
        raise RuntimeError(f"拒绝覆盖：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_ws = out_dir / "odm_texturing"
    tex_ws.mkdir(parents=True, exist_ok=True)
    mvs_ws = out_dir / "openmvs" / "openmvs"
    mvs_ws.mkdir(parents=True, exist_ok=True)
    _log(f"out={out_dir}", log_path)

    dense_mesh = DenseResult(
        points=pts.astype(np.float32), colors=np.asarray(site_cols, np.uint8),
        point_count_raw=int(len(pts)), point_count=int(len(pts)),
        voxel_size=0.05, cameras=cameras, up_vector=sfm_up)

    s = Settings(image_dir=Path(photo_dir), output_root=output_root)
    s.mesh_style = "lod2"
    s.lod_color_mode = "standard"
    s.texture_mesh = False
    s.lod_detail = True
    s.lod_detect_windows = bool(detect_windows)
    if doors_from_photo:
        s.lod_door_source = "photo"
        s.lod_detect_doors = True
        if door_debug_dir:
            s.lod_door_debug_dir = str(door_debug_dir)
        if door_extra:
            _ex: dict = {}
            for _spec in door_extra:
                try:
                    _stem, _vals = str(_spec).split(":", 1)
                    _u, _y, _w, _h = (float(v) for v in _vals.split(","))
                except Exception:
                    continue
                _ex.setdefault(_stem.strip(), []).append((_u, _y, _w, _h))
            s.lod_door_extra = _ex
        if door_skip_edges:
            s.lod_door_skip_edges = [x.strip() for x in
                                     str(door_skip_edges).split(",") if x.strip()]
    if windows_from_photo:
        s.lod_window_source = "photo"
        s.lod_window_score = float(window_score)
        if window_debug_dir:
            s.lod_window_debug_dir = str(window_debug_dir)
    if detect_windows:
        try:
            from recon.windows import detect_footprint
            _ring = ([[float(a), float(b)] for a, b in
                      (tok.split(",") for tok in footprint.split(";"))]
                     if footprint else [])
            if _ring:
                _gy = float(np.percentile(pts[:, 1], 5))
                _ey = float(np.percentile(pts[:, 1], 90))
                s.lod_window_boxes = detect_footprint(
                    pts, cols, _ring, _gy, _ey)
                _log(f"窗洞检测：{sum(len(v) for v in s.lod_window_boxes.values())} 个"
                     f"，{len(s.lod_window_boxes)} 面墙", log_path)
        except Exception as _e:
            _log(f"窗洞检测失败：{_e}", log_path)
    s.lod_manual_cuts = list(cuts or [])
    s.lod_shed_driveway_open = bool(driveway)
    if footprint:
        _fp = []
        for tok in str(footprint).split(";"):
            xv, zv = tok.split(",")
            _fp.append([float(xv), float(zv)])
        s.lod_manual_footprint = _fp

    prepared = None
    if primary_roof or adjacent_roof:
        from recon.large_roof import extract_primary_roof
        prepared = extract_primary_roof(dense_mesh.points,
                                        log=lambda m: _log(m, log_path),
                                        include_adjacent=adjacent_roof)
    mesh = lod.run_mesh(sfm, mvs_ws, dense_mesh, tex_ws, s,
                       log=lambda m: _log(m, log_path), prepared_buildings=prepared,
                       detect_prepared_openings=adjacent_roof)
    if mesh is None:
        raise RuntimeError("run_mesh 返回 None")

    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.triangles, np.int32)
    N = ensure_vertex_normals(V, F, getattr(mesh, "normals", None))
    mesh.normals = N
    # 标准色成果不挂照片图集
    mesh.uvs = None
    mesh.texture_path = None

    for src, dst in ((mesh.ply_path, out_dir / "model_mesh.ply"),
                     (mesh.obj_path, out_dir / "model.obj")):
        try:
            if src and Path(src).exists():
                shutil.copy2(src, dst)
        except Exception as exc:
            _log(f"copy {src}: {exc}", log_path)
    detailed = tex_ws / "model_detailed.obj"
    if detailed.exists():
        try:
            shutil.copy2(detailed, out_dir / "model_detailed.obj")
            mt = tex_ws / "model_detailed.mtl"
            if mt.exists():
                shutil.copy2(mt, out_dir / "model_detailed.mtl")
        except Exception:
            pass

    for name in ("thumbnail.jpg", "contact_sheet.jpg", "options.json",
                 "images.json", "capture_metadata.json"):
        srcp = source_run / name
        if srcp.exists():
            shutil.copy2(srcp, out_dir / name)

    report = dict(report0) if report0 else {}
    meta = _load_json(tex_ws / "mesh_meta.json")
    mesh_info = dict(report.get("mesh") or {})
    mesh_info.pop("texture_atlas", None)
    mesh_info.pop("texture_px", None)
    mesh_info.update({
        "vertices": int(len(V)),
        "faces": int(len(F)),
        "textured": False,
        "texture_atlas": "",
        "uv_flip": 0,
        "color_mode": "standard",
        "texture_backend": meta.get("texture_backend", "standard_colors"),
        "source_run": str(source_run),
        "source_cloud": str(cloud),
        "remesh": ("lod2_primary_and_adjacent_roof" if adjacent_roof else
                   "lod2_primary_roof" if primary_roof else "lod2_default_run_mesh"),
        "buildings": int(meta.get("buildings") or 0),
        "face_types": meta.get("face_types") or {},
        "buildings_detail": meta.get("buildings_detail") or [],
        "has_ground_plane": bool(meta.get("has_ground_plane")),
    })
    report["mesh"] = mesh_info
    report.pop("texture_atlas", None)
    report["created"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    notes = [n for n in (report.get("notes") or [])
             if "正射贴图" not in str(n) and "照片图集" not in str(n)]
    notes.append(
        "本成果在已有点云上走默认 LOD2 重网格（多视角取色，证据不足时使用标准色），"
        "未重跑空三/稠密，未自动加载照片图集。"
    )
    # 雨棚依据
    for bd in mesh_info.get("buildings_detail") or []:
        if bd.get("kind") == "canopy" and bd.get("canopy_basis"):
            notes.append(f"入口雨棚依据：{bd.get('canopy_basis')}")
    report["notes"] = notes
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    view_pts, view_cols = pts, site_cols
    if len(pts) > 800_000:
        zview = source_run / "viewer_data.npz"
        if zview.exists():
            zv = np.load(zview, allow_pickle=False)
            view_pts = np.asarray(zv["points"], np.float32)
            view_cols = np.asarray(zv["point_colors"], np.uint8)
            zv.close()
        else:
            rng = np.random.default_rng(7)
            idx = rng.choice(len(pts), 800_000, replace=False)
            view_pts, view_cols = pts[idx], site_cols[idx]
    dense_view = DenseResult(
        points=np.asarray(view_pts, np.float32),
        colors=np.asarray(view_cols, np.uint8),
        point_count_raw=int(len(view_pts)), point_count=int(len(view_pts)),
        voxel_size=0.05, cameras=cameras, up_vector=sfm_up)
    npz_path = write_viewer_data(out_dir, dense_view, mesh)
    _log(f"wrote {npz_path} size={npz_path.stat().st_size}", log_path)

    readme = source_run / "README.txt"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    banner = (
        f"LOD2 remesh (default run_mesh)  {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"source_run: {source_run}\n"
        f"cloud: {cloud}\n"
        f"materials: {mesh_info['texture_backend']}   lod_detail: on\n"
        f"vertices: {len(V)}   faces: {len(F)}\n"
        "打开：完全重启软件 → 历史成果 → 本目录；勾选「网格」，关闭「纹理」。\n\n"
    )
    (out_dir / "README.txt").write_text(banner + text, encoding="utf-8")
    if (source_run / "README.md").exists() and not (out_dir / "README.md").exists():
        shutil.copy2(source_run / "README.md", out_dir / "README.md")
    # 保证有一个 README
    if not (out_dir / "README").exists() and not (out_dir / "README.md").exists():
        (out_dir / "README").write_text(banner, encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LOD2 remesh only (no SfM/dense)")
    parser.add_argument("--cloud", required=True, help="dense/nogreen npz")
    parser.add_argument("--source-run", required=True, help="已有成果目录（相机/report）")
    parser.add_argument("--output-root", default="", help="默认沿用项目 output")
    parser.add_argument("--name-prefix", default="remesh_lod2")
    parser.add_argument("--colors-cloud", default="", help="可选：带点色的 dense.npz")
    parser.add_argument("--log", default="")
    roof_mode = parser.add_mutually_exclusive_group()
    roof_mode.add_argument("--primary-roof", action="store_true",
                           help="仅按高覆盖度矩形屋面重建主厂房体量")
    roof_mode.add_argument("--adjacent-roof", action="store_true",
                           help="重建主厂房和有独立屋面支撑的邻近长条建筑")
    parser.add_argument("--cut-x", type=float, default=0.0, help="人工标定的竖向切分线 x")
    parser.add_argument("--driveway", action="store_true", help="棚屋车道长边强制敞口")
    parser.add_argument("--footprint", default="", help="人工主楼足迹 x,z;x,z;...")
    parser.add_argument("--detect-windows", action="store_true",
                        help="立面窗洞检测驱动布窗（点云暗窗启发式）")
    parser.add_argument("--windows-from-photo", action="store_true",
                        help="照片检窗（win_det_heatmaps）：立面整流后检窗，失败回退示意窗")
    parser.add_argument("--doors-from-photo", action="store_true",
                        help="照片检门：只摆两法共识的高置信正门，其余仍用示意门")
    parser.add_argument("--door-skip-edges", default="",
                        help="这些立面不摆门（整流 stem，如 b0_e0,b0_e2；用户标注）")
    parser.add_argument("--door-extra", action="append", default=[],
                        metavar="STEM:U,Y,W,H",
                        help="人工标定的门位（可重复），如 b0_e12:1.92,1.37,0.76,2.74")
    parser.add_argument("--door-debug-dir", default="",
                        help="把检门的正射/中间结果留在该目录")
    parser.add_argument("--window-score", type=float, default=0.5,
                        help="照片检窗 score 阈值（默认 0.5）")
    parser.add_argument("--window-debug-dir", default="",
                        help="把整流后的立面切块留在该目录，便于核对")
    parser.add_argument("--cut-z", type=float, default=0.0, help="人工标定的横向切分线 z")
    args = parser.parse_args(argv)

    source_run = Path(args.source_run)
    if args.output_root:
        output_root = Path(args.output_root)
    else:
        # 不改 settings.output_root 默认值；本跑次写到源成果的上一级或仓库 output
        if source_run.parent.name.lower() == "output" or source_run.parent.exists():
            output_root = source_run.parent
        else:
            output_root = Path(__file__).resolve().parents[1] / "output"
    log_path = Path(args.log) if args.log else None
    colors = Path(args.colors_cloud) if args.colors_cloud else None
    try:
        cuts = []
        if args.cut_x:
            cuts.append((0, float(args.cut_x)))
        if args.cut_z:
            cuts.append((2, float(args.cut_z)))
        out = remesh_lod2(Path(args.cloud), source_run, output_root,
                          args.name_prefix, colors_cloud=colors, log_path=log_path,
                          cuts=cuts, driveway=bool(args.driveway),
                          footprint=args.footprint,
                          detect_windows=bool(args.detect_windows),
                          windows_from_photo=bool(args.windows_from_photo),
                          doors_from_photo=bool(args.doors_from_photo),
                          door_debug_dir=str(args.door_debug_dir),
                          door_skip_edges=str(args.door_skip_edges),
                          door_extra=list(args.door_extra or []),
                          window_score=float(args.window_score),
                          window_debug_dir=str(args.window_debug_dir),
                          primary_roof=args.primary_roof,
                          adjacent_roof=args.adjacent_roof)
        _log(f"DONE {out}", log_path)
        return 0
    except Exception:
        _log("fatal:\n" + traceback.format_exc(), log_path)
        return 1


if __name__ == "__main__":
    sys.exit(main())
