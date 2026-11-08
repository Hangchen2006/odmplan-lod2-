# -*- coding: utf-8 -*-
"""Export the reconstructed mesh as 3D Tiles 1.0 B3DM.

B3DM = binary glTF (GLB) + a small feature table.  The mesh is written with
per-vertex colors (COLOR_0), placed in a local ENU frame, and the tileset root
transform maps that ENU frame to WGS84 ECEF.  This is a single-tile tileset
(BATCH_LENGTH=0) suitable for CesiumJS / Cesium for Unreal / 3D Tiles viewers.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def ecef_from_geodetic(lat_deg: float, lon_deg: float, h: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    return np.array([
        (n + h) * cos_lat * cos_lon,
        (n + h) * cos_lat * sin_lon,
        (n * (1.0 - WGS84_E2) + h) * sin_lat,
    ], np.float64)


def enu_basis(lat_deg: float, lon_deg: float):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)
    east = np.array([-so, co, 0.0])
    north = np.array([-sl * co, -sl * so, cl])
    up = np.array([cl * co, cl * so, sl])
    return east, north, up


def _pad4(b: bytes) -> bytes:
    return b + b"\x00" * ((4 - len(b) % 4) % 4)


def _make_glb(vertices_gltf: np.ndarray, normals_gltf: np.ndarray,
              colors: np.ndarray, triangles: np.ndarray,
              uvs: np.ndarray | None = None,
              texture_bytes: bytes | None = None,
              texture_mime: str = "image/png") -> bytes:
    vertices = np.ascontiguousarray(vertices_gltf, np.float32)
    normals = np.ascontiguousarray(normals_gltf, np.float32)
    if len(normals) != len(vertices):
        normals = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (len(vertices), 1))
    idx = np.ascontiguousarray(np.asarray(triangles, np.uint32).reshape(-1))
    use_tex = (uvs is not None and len(uvs) == len(vertices)
               and texture_bytes is not None and len(texture_bytes) > 0)

    pos_bytes = vertices.tobytes()
    nor_bytes = normals.tobytes()
    idx_bytes = idx.tobytes()
    uv_bytes = (np.ascontiguousarray(np.asarray(uvs, np.float32)
                                     .reshape(-1, 2)).tobytes() if use_tex else b"")
    if use_tex:
        col_bytes = b""
        rgba = None
    else:
        rgbs = np.asarray(colors, np.uint8)
        if rgbs.ndim != 2 or rgbs.shape[1] < 3 or len(rgbs) != len(vertices):
            rgbs = np.full((len(vertices), 3), 190, np.uint8)
        rgba = np.concatenate([rgbs[:, :3],
                               np.full((len(vertices), 1), 255, np.uint8)], axis=1)
        rgba = np.ascontiguousarray(rgba, np.uint8)
        col_bytes = rgba.tobytes()

    binary = bytearray()
    views: list[dict] = []

    def put(blob: bytes, target: int | None = None) -> int:
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)
        binary.extend(blob)
        v = {"buffer": 0, "byteOffset": offset, "byteLength": len(blob)}
        if target is not None:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    v_pos = put(pos_bytes, 34962)
    v_nor = put(nor_bytes, 34962)
    if use_tex:
        v_uv = put(uv_bytes, 34962)
    else:
        v_col = put(col_bytes, 34962)
    v_idx = put(idx_bytes, 34963)
    if use_tex:
        v_img = put(texture_bytes)

    mn = vertices.min(axis=0).astype(float).tolist()
    mx = vertices.max(axis=0).astype(float).tolist()
    accessors = [
        {"bufferView": v_pos, "componentType": 5126, "count": int(len(vertices)),
         "type": "VEC3", "min": mn, "max": mx},
        {"bufferView": v_nor, "componentType": 5126, "count": int(len(normals)),
         "type": "VEC3"},
    ]
    if use_tex:
        attributes = {"POSITION": 0, "NORMAL": 1}
        accessors.append({"bufferView": v_uv, "componentType": 5126,
                          "count": int(len(uv_bytes) // 8), "type": "VEC2"})
        attributes["TEXCOORD_0"] = 2
    else:
        attributes = {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}
        accessors.append({"bufferView": v_col, "componentType": 5121,
                          "normalized": True, "count": int(len(rgba)),
                          "type": "VEC4"})
    accessors.append({"bufferView": v_idx, "componentType": 5125,
                      "count": int(len(idx)), "type": "SCALAR"})

    gltf = {
        "asset": {"version": "2.0", "generator": "odmplan B3DM exporter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "odmplan mesh"}],
        "meshes": [{
            "name": "odmplan mesh",
            "primitives": [{
                "attributes": attributes,
                "indices": 3,
                "material": 0,
                "mode": 4,
            }],
        }],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    if use_tex:
        gltf["materials"] = [{
            "name": "textured",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "doubleSided": True,
        }]
        gltf["textures"] = [{"source": 0, "sampler": 0}]
        gltf["images"] = [{"bufferView": v_img, "mimeType": texture_mime}]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987,
                             "wrapS": 33071, "wrapT": 33071}]
    else:
        gltf["materials"] = [{
            "name": "vertex-color",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "doubleSided": True,
        }]

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    bin_bytes = _pad4(bytes(binary))
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, total)
    out += struct.pack("<I4s", len(json_bytes), b"JSON")
    out += json_bytes
    out += struct.pack("<I4s", len(bin_bytes), b"BIN\x00")
    out += bin_bytes
    return bytes(out)


def _make_b3dm(glb: bytes) -> bytes:
    ft = json.dumps({"BATCH_LENGTH": 0}, separators=(",", ":")).encode("ascii")
    ft += b" " * ((8 - len(ft) % 8) % 8)
    total = 28 + len(ft) + len(glb)
    header = struct.pack("<4sIIIIII", b"b3dm", 1, total,
                         len(ft), 0, 0, 0)
    return header + ft + glb


def _preview_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Orbit3D - 3D Tiles B3DM</title>
  <script src="https://cesium.com/downloads/cesiumjs/releases/1.121/Build/Cesium/Cesium.js"></script>
  <link href="https://cesium.com/downloads/cesiumjs/releases/1.121/Build/Cesium/Widgets/widgets.css" rel="stylesheet">
  <style>html,body,#cesiumContainer{width:100%;height:100%;margin:0;overflow:hidden;background:#111}</style>
</head>
<body>
<div id="cesiumContainer"></div>
<script>
const viewer = new Cesium.Viewer('cesiumContainer', {
  terrainProvider: new Cesium.EllipsoidTerrainProvider(),
  baseLayer: false,
  baseLayerPicker: false,
  animation: false,
  timeline: false,
  geocoder: false,
  sceneModePicker: false,
  navigationHelpButton: false,
  homeButton: true,
  fullscreenButton: true
});
viewer.scene.globe.show = false;
Cesium.Cesium3DTileset.fromUrl('tileset.json').then(function (tileset) {
  viewer.scene.primitives.add(tileset);
  viewer.zoomTo(tileset);
}).catch(function (err) {
  document.body.insertAdjacentHTML('beforeend',
    '<pre style="position:absolute;left:16px;bottom:16px;color:#f88;background:#000c;padding:12px;z-index:9">' +
    'B3DM 加载失败（请用本地 HTTP 服务打开本页，不要直接 file:// 打开）：\\n' + err + '</pre>');
});
</script>
</body>
</html>
"""


def _geo_origin(sfm):
    geo = (sfm.geo or {})
    origin = geo.get("origin") or {}
    try:
        lat = float(origin["lat"]); lon = float(origin["lon"]); alt = float(origin["alt"])
    except Exception as exc:
        raise RuntimeError("B3DM 需要 RTK/Sim3 地理原点") from exc
    return lat, lon, alt


def _root_transform(lat: float, lon: float, alt: float) -> list[float]:
    oe = ecef_from_geodetic(lat, lon, alt)
    east, north, up = enu_basis(lat, lon)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 0] = east
    transform[:3, 1] = north
    transform[:3, 2] = up
    transform[:3, 3] = oe
    return [float(x) for x in transform.flatten(order="F")]


def _box_from_enu(enu: np.ndarray) -> list[float]:
    lo = enu.min(axis=0) - 0.5
    hi = enu.max(axis=0) + 0.5
    c = (lo + hi) * 0.5
    h = np.maximum((hi - lo) * 0.5, 0.5)
    return [float(c[0]), float(c[1]), float(c[2]),
            float(h[0]), 0.0, 0.0,
            0.0, float(h[1]), 0.0,
            0.0, 0.0, float(h[2])]


def _mesh_to_enu_parts(mesh, sfm):
    vertices = np.asarray(mesh.vertices, np.float64)
    triangles = np.asarray(mesh.triangles, np.int64)
    colors = np.asarray(mesh.colors, np.uint8) if mesh.colors is not None else None
    normals = np.asarray(mesh.normals, np.float64) if mesh.normals is not None else None
    if len(vertices) == 0 or len(triangles) == 0:
        raise RuntimeError("B3DM 导出需要非空三角网格")
    from .mvs import _rot_align_up
    r_up = _rot_align_up(np.asarray(sfm.up_vector, np.float64))
    enu = vertices @ r_up
    if normals is not None and len(normals) == len(vertices):
        normals_enu = normals @ r_up
    else:
        normals_enu = np.tile(np.array([0.0, 0.0, 1.0]), (len(vertices), 1))
    uv = getattr(mesh, "uvs", None)
    if uv is not None and len(uv) != len(vertices):
        uv = None
    tex_path = getattr(mesh, "texture_path", None)
    tex_bytes = None
    tex_mime = "image/png"
    if uv is not None and tex_path is not None and Path(tex_path).exists():
        tex_bytes = Path(tex_path).read_bytes()
        ext = Path(tex_path).suffix.lower()
        tex_mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    return enu, triangles, colors, normals_enu, uv, tex_bytes, tex_mime


def _write_b3dm_chunk(enu, triangles, colors, normals_enu, uv, tex_bytes, tex_mime,
                      out_path: Path) -> int:
    gltf_v = np.stack([enu[:, 0], enu[:, 2], -enu[:, 1]], axis=1)
    gltf_n = np.stack([normals_enu[:, 0], normals_enu[:, 2], -normals_enu[:, 1]], axis=1)
    glb = _make_glb(gltf_v, gltf_n, colors, triangles, uv, tex_bytes, tex_mime)
    blob = _make_b3dm(glb)
    Path(out_path).write_bytes(blob)
    return len(blob)


def _should_tile(n_tris: int, extent_xy: float, settings) -> bool:
    mode = str(getattr(settings, "tiles_mode", "auto") or "auto").lower()
    if mode == "single":
        return False
    if mode == "grid":
        return True
    max_tris = int(getattr(settings, "tiles_max_tris", 250_000) or 250_000)
    tile_m = float(getattr(settings, "tiles_size_m", 40.0) or 40.0)
    return n_tris > max_tris or extent_xy > tile_m * 1.6


def export_tiled(mesh, sfm, out_dir: Path, tile_size_m: float = 40.0,
                 settings=None) -> dict:
    """按 ENU XY 网格切块，写 tileset.json + tile_ix_iy.b3dm（并保留 model.b3dm 兼容）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enu, triangles, colors, normals_enu, uv, tex_bytes, tex_mime = _mesh_to_enu_parts(
        mesh, sfm)
    lat, lon, alt = _geo_origin(sfm)
    transform = _root_transform(lat, lon, alt)
    tile_size_m = float(tile_size_m or getattr(settings, "tiles_size_m", 40.0) or 40.0)
    tile_size_m = max(5.0, tile_size_m)

    centroids = (enu[triangles[:, 0]] + enu[triangles[:, 1]] + enu[triangles[:, 2]]) / 3.0
    x0 = float(np.floor(centroids[:, 0].min() / tile_size_m) * tile_size_m)
    y0 = float(np.floor(centroids[:, 1].min() / tile_size_m) * tile_size_m)
    ix = np.floor((centroids[:, 0] - x0) / tile_size_m).astype(np.int32)
    iy = np.floor((centroids[:, 1] - y0) / tile_size_m).astype(np.int32)

    children = []
    total_bytes = 0
    tile_count = 0
    # 先写整模兼容块
    total_bytes += _write_b3dm_chunk(
        enu, triangles, colors, normals_enu, uv, tex_bytes, tex_mime,
        out_dir / "model.b3dm")

    for cx in sorted(set(ix.tolist())):
        for cy in sorted(set(iy.tolist())):
            mask = (ix == cx) & (iy == cy)
            if not np.any(mask):
                continue
            faces = triangles[mask]
            used = np.unique(faces.reshape(-1))
            remap = -np.ones(len(enu), np.int64)
            remap[used] = np.arange(len(used), dtype=np.int64)
            sub_v = enu[used]
            sub_n = normals_enu[used]
            sub_f = remap[faces]
            sub_c = colors[used] if colors is not None and len(colors) == len(enu) else colors
            sub_uv = uv[used] if uv is not None and len(uv) == len(enu) else None
            name = f"tile_{cx}_{cy}.b3dm"
            nbytes = _write_b3dm_chunk(
                sub_v, sub_f, sub_c, sub_n, sub_uv, tex_bytes, tex_mime,
                out_dir / name)
            total_bytes += nbytes
            tile_count += 1
            children.append({
                "boundingVolume": {"box": _box_from_enu(sub_v)},
                "geometricError": 1.0,
                "content": {"uri": name},
            })

    root_box = _box_from_enu(enu)
    if tile_count <= 1:
        tileset = {
            "asset": {"version": "1.0", "generator": "odmplan B3DM exporter"},
            "geometricError": 4.0,
            "root": {
                "boundingVolume": {"box": root_box},
                "geometricError": 2.0,
                "refine": "ADD",
                "transform": transform,
                "content": {"uri": "model.b3dm"},
            },
        }
        mode = "single"
    else:
        tileset = {
            "asset": {"version": "1.0", "generator": "odmplan B3DM exporter"},
            "geometricError": max(8.0, tile_size_m),
            "root": {
                "boundingVolume": {"box": root_box},
                "geometricError": max(4.0, tile_size_m * 0.5),
                "refine": "ADD",
                "transform": transform,
                "children": children,
            },
        }
        mode = "grid"

    (out_dir / "tileset.json").write_text(
        json.dumps(tileset, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "preview.html").write_text(_preview_html(), encoding="utf-8")
    summary = {
        "format": "3D Tiles 1.0 / B3DM",
        "mode": mode,
        "tile_count": int(tile_count if mode == "grid" else 1),
        "tile_size_m": float(tile_size_m),
        "vertices": int(len(enu)),
        "triangles": int(len(triangles)),
        "textured": bool(tex_bytes),
        "texture_mime": tex_mime if tex_bytes else "",
        "bytes": int(total_bytes),
        "origin": {"lat": lat, "lon": lon, "alt": alt},
        "tileset": str(out_dir / "tileset.json"),
        "b3dm": str(out_dir / "model.b3dm"),
    }
    (out_dir / "b3dm_meta.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def export(mesh, sfm, out_dir: Path, settings=None) -> dict:
    """Export MeshResult + SfMResult as tileset.json + B3DM（单块或 XY 分块）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enu, triangles, colors, normals_enu, uv, tex_bytes, tex_mime = _mesh_to_enu_parts(
        mesh, sfm)
    extent = float(max(float(np.ptp(enu[:, 0])), float(np.ptp(enu[:, 1]))))
    if settings is not None and _should_tile(len(triangles), extent, settings):
        return export_tiled(
            mesh, sfm, out_dir,
            tile_size_m=float(getattr(settings, "tiles_size_m", 40.0) or 40.0),
            settings=settings)

    lat, lon, alt = _geo_origin(sfm)
    nbytes = _write_b3dm_chunk(
        enu, triangles, colors, normals_enu, uv, tex_bytes, tex_mime,
        out_dir / "model.b3dm")
    tileset = {
        "asset": {"version": "1.0", "generator": "odmplan B3DM exporter"},
        "geometricError": 4.0,
        "root": {
            "boundingVolume": {"box": _box_from_enu(enu)},
            "geometricError": 2.0,
            "refine": "ADD",
            "transform": _root_transform(lat, lon, alt),
            "content": {"uri": "model.b3dm"},
        },
    }
    (out_dir / "tileset.json").write_text(
        json.dumps(tileset, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "preview.html").write_text(_preview_html(), encoding="utf-8")
    summary = {
        "format": "3D Tiles 1.0 / B3DM",
        "mode": "single",
        "tile_count": 1,
        "vertices": int(len(enu)),
        "triangles": int(len(triangles)),
        "textured": bool(tex_bytes),
        "texture_mime": tex_mime if tex_bytes else "",
        "bytes": int(nbytes),
        "origin": {"lat": lat, "lon": lon, "alt": alt},
        "tileset": str(out_dir / "tileset.json"),
        "b3dm": str(out_dir / "model.b3dm"),
    }
    (out_dir / "b3dm_meta.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
