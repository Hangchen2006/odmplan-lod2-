# -*- coding: utf-8 -*-
"""ODM 风格的照片元数据模型（从 ODM-master 的 ``opendm/photo.py`` 移植）。

ODM 的照片模型要同时覆盖 EXIF、XMP、GPS、云台姿态和波段信息。本文件只保留
无人机可见光/热红外影像需要的字段，并用 Pillow 读取，避免引入 ODM 运行时依赖
（exifread / xmltodict / opensfm 在本机都没有安装）。

字段命名尽量与 ODM 保持一致：``latitude`` / ``longitude`` / ``altitude`` /
``yaw`` / ``pitch`` / ``roll`` / ``focal`` / ``focal_ratio`` / ``band_name``。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import Image

# 与 ODM 相同的波段别名（Dataset 阶段用于分组，避免把热红外混进 RGB 空三）
BAND_ALIASES = {
    "RED": "Red", "GREEN": "Green", "BLUE": "Blue",
    "NIR": "NIR", "REDEDGE": "RedEdge", "LWIR": "LWIR",
    "THERMAL": "LWIR", "RGB": "RGB",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _num(value, default=float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default


@dataclass
class Photo:
    """单张无人机影像的元数据（对应 ODM_Photo 的精简版）。"""

    filename: str
    path: str = ""
    width: int = 0
    height: int = 0
    camera_make: str = ""
    camera_model: str = ""
    band_name: str = "RGB"
    utc_time: str = ""
    latitude: float = float("nan")
    longitude: float = float("nan")
    altitude: float = float("nan")
    relative_altitude: float = float("nan")
    gps_xy_stddev: float = float("nan")
    gps_z_stddev: float = float("nan")
    rtk_flag: str = ""
    gps_status: str = ""
    yaw: float = float("nan")          # 机头朝向（FlightYawDegree）
    pitch: float = float("nan")        # 云台俯仰
    roll: float = float("nan")
    gimbal_yaw: float = float("nan")
    gimbal_pitch: float = float("nan")
    gimbal_roll: float = float("nan")
    focal: float = float("nan")        # mm
    focal_35mm: float = float("nan")   # mm（35mm 等效）
    sensor_width: float = float("nan") # mm
    focal_ratio: float = float("nan")  # focal / sensor_width
    exposure_time: float = float("nan")
    iso: float = float("nan")
    lrf_target_distance: float = float("nan")
    lrf_target_alt: float = float("nan")
    extra: dict = field(default_factory=dict)

    # -- ODM 风格判断 ---------------------------------------------------
    def is_thermal(self) -> bool:
        band = (self.band_name or "").upper()
        if band in ("LWIR", "THERMAL"):
            return True
        name = Path(self.filename).stem.upper()
        return name.endswith("_T") or "_T_" in name

    def has_gps(self) -> bool:
        return math.isfinite(self.latitude) and math.isfinite(self.longitude)

    def has_altitude(self) -> bool:
        return math.isfinite(self.altitude)

    def has_orientation(self) -> bool:
        return (math.isfinite(self.pitch) and math.isfinite(self.roll)
                and math.isfinite(self.yaw if math.isfinite(self.yaw) else self.gimbal_yaw))

    def has_rtk(self) -> bool:
        return (str(self.gps_status).upper() == "RTK"
                or str(self.rtk_flag).strip() not in ("", "0", "nan"))

    @property
    def timestamp(self) -> str:
        return self.utc_time

    @property
    def focal_px(self) -> float:
        """估计像素焦距（用于界面展示；建图时由 COLMAP 自己读 EXIF）。"""
        if math.isfinite(self.focal) and math.isfinite(self.focal_ratio) and self.width:
            return float(self.focal_ratio * self.width)
        if math.isfinite(self.focal_35mm) and self.width:
            return float(self.focal_35mm * self.width / 36.0)
        return float("nan")

    def to_legacy_dict(self) -> dict:
        """转换为 recon.dji / 报告沿用的元数据字典。"""
        return {
            "file": self.filename,
            "path": self.path,
            "width": int(self.width),
            "height": int(self.height),
            "model": self.camera_model,
            "make": self.camera_make,
            "band": self.band_name,
            "thermal": bool(self.is_thermal()),
            "timestamp": self.utc_time,
            "lat": float(self.latitude),
            "lon": float(self.longitude),
            "abs_alt": float(self.altitude),
            "rel_alt": float(self.relative_altitude),
            "gimbal_yaw": float(self.gimbal_yaw),
            "gimbal_pitch": float(self.gimbal_pitch),
            "gimbal_roll": float(self.gimbal_roll),
            "yaw": float(self.yaw),
            "pitch": float(self.pitch),
            "roll": float(self.roll),
            "rtk": self.gps_status,
            "rtk_flag": self.rtk_flag,
            "rtk_std_lat": float(self.gps_xy_stddev),
            "rtk_std_lon": float(self.gps_xy_stddev),
            "rtk_std_hgt": float(self.gps_z_stddev),
            "lrf_alt": float(self.lrf_target_alt),
            "lrf_dist": float(self.lrf_target_distance),
            "focal_mm": float(self.focal),
            "focal_px": float(self.focal_px),
            "has_gps": bool(self.has_gps()),
            "is_rtk": bool(self.has_rtk()),
        }


# ----------------------------------------------------------------------
# XMP / EXIF 读取
def _xmp_text(path: Path) -> str:
    try:
        with Image.open(path) as im:
            raw = im.info.get("xmp", "")
            if isinstance(raw, bytes):
                return raw.decode("utf-8", "replace")
            return raw or ""
    except Exception:
        return ""


def _xmp_get(xmp: str, *keys: str, default: str = "") -> str:
    """按 ``key="value"`` 或 ``<key>value</key>`` 两种写法取值。"""
    for key in keys:
        m = re.search(re.escape(key) + r'="([^"]*)"', xmp)
        if m:
            return m.group(1).strip()
    for key in keys:
        m = re.search(r"<" + re.escape(key) + r">([^<]*)</" + re.escape(key) + ">", xmp)
        if m:
            return m.group(1).strip()
    return default


def _xmp_float(xmp: str, *keys: str, default=float("nan")) -> float:
    return _num(_xmp_get(xmp, *keys), default)


def _ratio(value) -> float:
    """PIL 的 IFDRational / tuple -> float。"""
    try:
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1]) if value[1] else float("nan")
        return float(value)
    except Exception:
        return float("nan")


def _exif_gps(exif) -> tuple[float, float, float]:
    lat = lon = alt = float("nan")
    try:
        gps = exif.get_ifd(0x8825)
        if gps:
            def dms(values, ref):
                try:
                    d, m, s = (float(values[0]), float(values[1]), float(values[2]))
                    v = d + m / 60.0 + s / 3600.0
                    if str(ref) in ("S", "W"):
                        v = -v
                    return v
                except Exception:
                    return float("nan")
            if 2 in gps and 1 in gps:
                lat = dms(gps[2], gps.get(1, "N"))
            if 4 in gps and 3 in gps:
                lon = dms(gps[4], gps.get(3, "E"))
            if 6 in gps:
                alt = _ratio(gps[6])
    except Exception:
        pass
    return lat, lon, alt


def parse_photo(path: str | Path) -> Photo:
    """读取一张影像的 EXIF + XMP，返回 ODM 风格 Photo。"""
    path = Path(path)
    photo = Photo(filename=path.name, path=str(path))
    try:
        with Image.open(path) as im:
            photo.width, photo.height = im.size
            exif = im.getexif()
            # 关键拍摄参数在 Exif SubIFD（0x8769），不在 IFD0
            try:
                sub = exif.get_ifd(0x8769) or {}
            except Exception:
                sub = {}
            photo.camera_make = str(exif.get(271, "") or sub.get(271, "") or "").strip()
            photo.camera_model = str(exif.get(272, "") or sub.get(272, "") or "").strip()
            photo.utc_time = str(sub.get(36867) or exif.get(36867)
                                 or exif.get(306) or "").strip()
            photo.focal = _ratio(sub.get(37386, exif.get(37386)))
            photo.focal_35mm = _ratio(sub.get(41989, exif.get(41989)))
            photo.iso = _ratio(sub.get(34855, exif.get(34855)))
            photo.exposure_time = _ratio(sub.get(33434, exif.get(33434)))
            lat, lon, alt = _exif_gps(exif)
            photo.latitude, photo.longitude, photo.altitude = lat, lon, alt
    except Exception:
        pass

    xmp = _xmp_text(path)
    if xmp:
        photo.camera_make = photo.camera_make or _xmp_get(xmp, "tiff:Make")
        photo.camera_model = photo.camera_model or _xmp_get(xmp, "tiff:Model", "Camera:Model")
        photo.utc_time = _xmp_get(xmp, "xmp:CreateDate", "exif:DateTimeOriginal") or photo.utc_time
        # DJI 新老固件字段名不同，两种都认
        lat = _xmp_float(xmp, "drone-dji:GpsLatitude", "drone-dji:Latitude")
        lon = _xmp_float(xmp, "drone-dji:GpsLongitude", "drone-dji:Longitude")
        alt = _xmp_float(xmp, "drone-dji:AbsoluteAltitude", "drone-dji:Altitude")
        if math.isfinite(lat):
            photo.latitude = lat
        if math.isfinite(lon):
            photo.longitude = lon
        if math.isfinite(alt):
            photo.altitude = alt
        photo.relative_altitude = _xmp_float(xmp, "drone-dji:RelativeAltitude")
        photo.gps_status = _xmp_get(xmp, "drone-dji:GpsStatus")
        photo.rtk_flag = _xmp_get(xmp, "drone-dji:RtkFlag")
        photo.gps_xy_stddev = _xmp_float(
            xmp, "drone-dji:RtkStdLat")
        std_lon = _xmp_float(xmp, "drone-dji:RtkStdLon")
        std_hgt = _xmp_float(xmp, "drone-dji:RtkStdHgt")
        if math.isfinite(std_lon):
            photo.gps_xy_stddev = (max(photo.gps_xy_stddev, std_lon)
                                   if math.isfinite(photo.gps_xy_stddev) else std_lon)
        if math.isfinite(std_hgt):
            photo.gps_z_stddev = std_hgt
        photo.gimbal_yaw = _xmp_float(xmp, "drone-dji:GimbalYawDegree")
        photo.gimbal_pitch = _xmp_float(xmp, "drone-dji:GimbalPitchDegree")
        photo.gimbal_roll = _xmp_float(xmp, "drone-dji:GimbalRollDegree")
        photo.yaw = _xmp_float(xmp, "drone-dji:FlightYawDegree")
        photo.pitch = photo.gimbal_pitch
        photo.roll = photo.gimbal_roll
        photo.lrf_target_distance = _xmp_float(xmp, "drone-dji:LRFTargetDistance")
        photo.lrf_target_alt = _xmp_float(xmp, "drone-dji:LRFTargetAlt")
        focal_mm = _xmp_float(xmp, "drone-dji:FocalLength", "Camera:FocalLength")
        if math.isfinite(focal_mm) and focal_mm > 0:
            photo.focal = focal_mm
        if not photo.utc_time:
            photo.utc_time = _xmp_get(xmp, "exif:DateTimeOriginal")
        # 波段：DJI 双光数据用文件名区分；Altum 等多光谱用 XMP BandName
        band = _xmp_get(xmp, "Camera:BandName", "FLIR:BandName",
                        "dwml:BandName", "tiff:BandName")
        if band:
            key = re.sub(r"[^A-Za-z0-9]+", "", band).upper()
            photo.band_name = BAND_ALIASES.get(key, band)
        photo.extra["xmp_bytes"] = len(xmp)
        thermal_flag = _xmp_get(xmp, "drone-dji:ThermalVersion",
                                "FLIR:ThermalData", "Camera:BandName")
        if thermal_flag and "thermal" in thermal_flag.lower():
            photo.band_name = "LWIR"

    # 文件名兜底：DJI 双光 _T / _V
    stem = path.stem.upper()
    if stem.endswith("_T"):
        photo.band_name = "LWIR"
    elif stem.endswith("_V"):
        photo.band_name = "RGB"

    if not math.isfinite(photo.focal) or photo.focal <= 0:
        photo.focal = float("nan")

    # 传感器宽度：优先由 EXIF 的 35mm 等效焦距反推，其次查 DJI 机型表
    photo.sensor_width = _dji_sensor_width(photo.camera_model)
    if math.isfinite(photo.focal) and math.isfinite(photo.focal_35mm) and photo.focal_35mm > 0:
        photo.sensor_width = float(photo.focal * 36.0 / photo.focal_35mm)
        photo.focal_ratio = float(photo.focal_35mm / 36.0)
    elif math.isfinite(photo.focal) and math.isfinite(photo.sensor_width) and photo.sensor_width > 0:
        photo.focal_ratio = photo.focal / photo.sensor_width
    return photo


def _dji_sensor_width(model: str) -> float:
    """DJI 相机型号 -> 传感器宽度（mm）。取自公开参数，用于焦距先验展示。"""
    m = (model or "").upper()
    table = {
        "MAVIC3M": 17.3, "M3M": 17.3, "MAVIC3E": 17.3, "M3E": 17.3,
        "MAVIC3": 17.3, "MAVIC 3": 17.3,
        "MAVIC2": 13.2, "MAVIC 2": 13.2, "FC220": 13.2, "FC6310": 13.2,
        "PHANTOM4": 13.2, "P4P": 13.2, "FC330": 13.2,
        "MAVICMINI": 6.17, "MAVIC MINI": 6.17, "FC7203": 6.17,
        "MINI3": 9.6, "MINI 3": 9.6, "MINI4": 9.6, "MINI 4": 9.6,
        "AIR2S": 13.2, "AIR 2S": 13.2, "AIR3": 13.2, "AIR 3": 13.2,
        "ZH20T": 6.4, "M30": 6.4, "H20T": 6.4,
        "FC300": 6.17, "FC300X": 6.17,
    }
    for key, width in table.items():
        if key in m:
            return width
    return float("nan")


def parse_many(paths: list[Path]) -> list[Photo]:
    return [parse_photo(p) for p in paths]


def utc_seconds(photo: Photo) -> datetime | None:
    text = (photo.utc_time or "").strip()
    if not text:
        return None
    text = text.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except Exception:
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(text[:19], fmt)
            except Exception:
                continue
    return None
