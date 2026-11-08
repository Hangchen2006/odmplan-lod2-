# -*- coding: utf-8 -*-
"""ODM 兼容层。

本包把 ODM-master 中与无人机影像有关的纯 Python 逻辑移植过来：

* ``photo``   —— 对应 ``opendm/photo.py``：EXIF/XMP/RTK/云台/波段
* ``options`` —— 对应 ``opendm/config.py`` / ``settings.yaml``：选项与预设
* ``project`` —— 对应 ``dataset`` / ``odm_georeferencing``：工程目录与地理配准
* ``report``  —— 对应 ``odm_report``：stats.json / report.pdf

ODM 的原始实现依赖 exifread、xmltodict、opensfm 等运行时组件；这里用 Pillow
与 numpy 重写，目录与字段命名尽量对齐，便于归档对照。实际重建引擎是
COLMAP / OpenMVS，不是 NodeODM。
"""

__all__ = ["photo", "options", "project", "report"]
