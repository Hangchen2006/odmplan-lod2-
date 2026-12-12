# -*- coding: utf-8 -*-
import numpy as np
from PIL import Image
from pathlib import Path

from recon.colmap_mvs import choose_uv_flip


def test_choose_uv_flip_prefers_top_left_when_color_on_top(tmp_path: Path):
    # atlas: bright on top half, black on bottom half
    arr = np.zeros((64, 64, 3), np.uint8)
    arr[:32] = (200, 180, 160)
    tex = tmp_path / "t.png"
    Image.fromarray(arr).save(tex)
    # UVs in top half (image convention V small = top)
    uvs = np.array([[0.2, 0.1], [0.5, 0.2], [0.8, 0.15], [0.4, 0.25]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    assert choose_uv_flip(uvs, tex, faces=faces) is False


def test_choose_uv_flip_true_when_only_flip_hits_color(tmp_path: Path):
    arr = np.zeros((64, 64, 3), np.uint8)
    arr[:32] = (200, 180, 160)
    tex = tmp_path / "t.png"
    Image.fromarray(arr).save(tex)
    # UVs stored as OpenGL-bottom origin for the bright top content -> need flip
    uvs = np.array([[0.2, 0.9], [0.5, 0.8], [0.8, 0.85], [0.4, 0.75]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    assert choose_uv_flip(uvs, tex, faces=faces) is True
