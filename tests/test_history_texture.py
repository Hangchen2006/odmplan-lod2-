"""Exercise the --result path before Qt has created the GL context."""
from unittest.mock import MagicMock

import numpy as np


def test_textured_load_before_show_waits_for_context(tmp_path, monkeypatch):
    import app

    np.savez(tmp_path / "viewer_data.npz", mesh_vertices=np.eye(3),
             mesh_triangles=np.array([[0, 1, 2]]), mesh_uvs=np.zeros((3, 2)))
    win = MagicMock()
    win._find_texture.return_value = tmp_path / "texture.png"
    win.viewer.isValid.return_value = False
    win.viewer.has_texture.return_value = False
    win.stat_labels = {key: MagicMock() for key in
                       ("points", "faces", "texture", "ortho", "dsm", "scale")}
    win._refresh_texture_status_label = app.MainWindow._refresh_texture_status_label.__get__(win)
    timer = MagicMock()
    monkeypatch.setattr(app, "QTimer", timer)
    app.MainWindow._load_viewer_data(win, tmp_path)
    win.viewer.makeCurrent.assert_not_called()
    win.viewer.ensure_texture_uploaded.assert_not_called()
    timer.singleShot.assert_called_once_with(250, win._refresh_texture_status_label)
    win.viewer.has_texture.return_value = True
    timer.singleShot.call_args.args[1]()
    win.stat_labels["texture"].setText.assert_called_with("纹理已加载")
