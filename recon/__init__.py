# -*- coding: utf-8 -*-
"""odmplan 重建引擎。

复用 ``test/recon`` 中验证过的 SfM / MVS / 网格 / B3DM / 查看器模块，并按
ODM 风格补充数据集整理、正射影像与 DSM。各模块保持相互独立，可单独调用。
"""
from __future__ import annotations

__version__ = "1.0.0"
