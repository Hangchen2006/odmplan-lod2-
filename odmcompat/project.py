# -*- coding: utf-8 -*-
"""ODM 风格的工程目录与数据集整理（对应 ODM 的 ``dataset`` 阶段）。

目录命名沿用 OpenDroneMap：``images/``、``opensfm/``、``openmvs/``、
``odm_georeferencing/``、``odm_orthophoto/``、``odm_dem/``、``odm_report/``。
本工程不复制原始影像（508 MB），只记录选用清单；其余目录按需创建。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from odmcompat import photo as odm_photo


@dataclass
class Dataset:
    """一次重建使用的影像集合。"""

    directory: Path
    visible: list[Path] = field(default_factory=list)
    thermal: list[Path] = field(default_factory=list)
    other: list[Path] = field(default_factory=list)
    photos: list[odm_photo.Photo] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def all_images(self) -> list[Path]:
        return list(self.visible) + list(self.thermal) + list(self.other)

    @property
    def visible_photos(self) -> list[odm_photo.Photo]:
        """只返回可见光照片的元数据（双光目录里热红外尺寸不同，不能混用）。"""
        if not self.photos:
            return []
        names = {p.name for p in self.visible}
        selected = [p for p in self.photos if p.filename in names]
        return selected or self.photos

    @property
    def width(self) -> int:
        for p in self.visible_photos:
            if p.width:
                return int(p.width)
        return 0

    @property
    def height(self) -> int:
        for p in self.visible_photos:
            if p.height:
                return int(p.height)
        return 0

    @property
    def rtk_count(self) -> int:
        return sum(1 for p in self.visible_photos if p.has_rtk())

    @property
    def gps_count(self) -> int:
        return sum(1 for p in self.visible_photos if p.has_gps())

    @property
    def size_mb(self) -> float:
        total = 0
        for p in self.visible:
            try:
                total += p.stat().st_size
            except OSError:
                pass
        return total / 1024.0 / 1024.0

    def summary(self) -> str:
        photos = self.visible_photos
        if not photos:
            return "无可用影像"
        pitches = sorted({round(float(p.gimbal_pitch)) for p in photos
                          if math.isfinite(p.gimbal_pitch)})
        lats = [p.latitude for p in photos if p.has_gps()]
        lons = [p.longitude for p in photos if p.has_gps()]
        area = (f"范围 {min(lats):.5f}–{max(lats):.5f}°N / "
                f"{min(lons):.5f}–{max(lons):.5f}°E") if lats else "无 GPS"
        parts = [f"{len(self.visible)} 张可见光"]
        if self.thermal:
            parts.append(f"{len(self.thermal)} 张热红外（不参与几何）")
        parts.append(f"RTK {self.rtk_count} 张")
        if pitches:
            parts.append(f"云台俯仰 {pitches}")
        parts.append(area)
        return " · ".join(parts)


def scan_dataset(folder: str | Path, read_metadata: bool = True) -> Dataset:
    """扫描影像文件夹并按波段分组（ODM dataset 阶段的简化实现）。"""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"影像文件夹不存在：{folder}")
    files = sorted([p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in odm_photo.IMAGE_EXTS])
    if not files:
        raise RuntimeError(f"文件夹中没有可识别的影像：{folder}")
    ds = Dataset(directory=folder)
    if not read_metadata:
        ds.visible = files
        return ds

    for path in files:
        try:
            p = odm_photo.parse_photo(path)
        except Exception as exc:  # 单张损坏不影响整体
            ds.warnings.append(f"{path.name}: {exc}")
            p = odm_photo.Photo(filename=path.name, path=str(path))
        if p.is_thermal():
            ds.thermal.append(path)
        else:
            ds.visible.append(path)
        ds.photos.append(p)

    # 双光数据按文件名分组；没有 _V/_T 时全部视为可见光
    if not ds.visible and ds.thermal:
        ds.visible, ds.thermal = ds.thermal, []
        ds.warnings.append("未找到可见光影像，已将热红外影像作为几何输入。")
    return ds


class ProjectTree:
    """run 目录下与 ODM 对齐的子目录。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.images = self.root / "images"
        self.opensfm = self.root / "opensfm"
        self.openmvs = self.root / "openmvs"
        self.odm_georeferencing = self.root / "odm_georeferencing"
        self.odm_orthophoto = self.root / "odm_orthophoto"
        self.odm_dem = self.root / "odm_dem"
        self.odm_report = self.root / "odm_report"
        self.odm_texturing = self.root / "odm_texturing"
        self.tiles = self.root / "3dtiles"

    def ensure(self) -> "ProjectTree":
        for d in (self.root, self.images, self.opensfm, self.openmvs,
                  self.odm_georeferencing, self.odm_orthophoto, self.odm_dem,
                  self.odm_report, self.odm_texturing, self.tiles):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def rel(self, path: Path) -> str:
        try:
            return str(Path(path).relative_to(self.root)).replace("\\", "/")
        except Exception:
            return str(path)


def write_options(root: Path, options: dict) -> Path:
    """写 ODM 风格 ``options.json``。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "options.json"
    path.write_text(json.dumps(options, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_options(root: Path) -> dict:
    path = Path(root) / "options.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_georeferencing(tree: ProjectTree, geo: dict, settings=None) -> None:
    """写 ODM 风格的地理配准信息：coords.txt + georef.json。"""
    geo = dict(geo or {})
    origin = geo.get("origin") or {}
    lat = float(origin.get("lat", 0.0) or 0.0)
    lon = float(origin.get("lon", 0.0) or 0.0)
    alt = float(origin.get("alt", 0.0) or 0.0)
    scale = float(geo.get("scale", 1.0) or 1.0)
    tree.odm_georeferencing.mkdir(parents=True, exist_ok=True)

    lines = [
        "# odmplan georeferencing (local ENU)",
        "# origin: lon lat alt (WGS84)",
        f"{lon:.10f} {lat:.10f} {alt:.4f}",
        f"# scale (model units -> meters): {scale:.8f}",
        f"# camera_rmse_m: {float(geo.get('camera_rmse', 0.0) or 0.0):.4f}",
        "# the model is expressed in a local East-North-Up frame;",
        "# add origin to obtain WGS84 (lon/lat/alt).",
    ]
    (tree.odm_georeferencing / "coords.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "georeferenced": bool(geo.get("georeferenced", False)),
        "crs": "LOCAL_ENU",
        "origin": {"lat": lat, "lon": lon, "alt": alt},
        "scale": scale,
        "rotation": geo.get("rotation"),
        "translation": geo.get("translation"),
        "camera_rmse_m": geo.get("camera_rmse"),
        "camera_mae_m": geo.get("camera_mae"),
        "camera_max_error_m": geo.get("camera_max_error"),
        "inliers": geo.get("inliers"),
        "registered": geo.get("registered"),
        "source": "RTK/GPS Sim3",
    }
    (tree.odm_georeferencing / "georef.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_shots(tree: ProjectTree, sfm, geo: dict) -> Path | None:
    """写 ``odm_report/shots.geojson``（相机中心，WGS84）。

    ``sfm.cameras[*]["center"]`` 在 RTK Sim3 之后已经是局部 ENU 米制坐标，
    这里只做 ENU -> WGS84 的原点平移；没有地理配准时输出没有意义，直接跳过。
    """
    if not (geo or {}).get("georeferenced"):
        return None
    origin = (geo or {}).get("origin") or {}
    lat0 = float(origin.get("lat", 0.0) or 0.0)
    lon0 = float(origin.get("lon", 0.0) or 0.0)
    alt0 = float(origin.get("alt", 0.0) or 0.0)
    features = []
    coslat = math.cos(math.radians(lat0)) if lat0 else 1.0
    for cam in sfm.cameras:
        enu = np.asarray(cam.get("center", [0, 0, 0]), np.float64)
        lon = lon0 + enu[0] / (111320.0 * max(coslat, 1e-6))
        lat = lat0 + enu[1] / 110540.0
        alt = alt0 + enu[2]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat, alt]},
            "properties": {"filename": cam.get("name", ""),
                           "image_id": int(cam.get("image_id", 0))},
        })
    if not features:
        return None
    tree.odm_report.mkdir(parents=True, exist_ok=True)
    payload = {"type": "FeatureCollection", "features": features}
    path = tree.odm_report / "shots.geojson"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path
