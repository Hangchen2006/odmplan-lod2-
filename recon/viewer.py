# -*- coding: utf-8 -*-
"""嵌入式 OpenGL 三维查看器（QOpenGLWidget + 着色器）。"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np
from OpenGL import GL
from PyQt5.QtCore import QPoint, Qt, QTimer
from PyQt5.QtGui import QMatrix4x4, QSurfaceFormat, QVector3D
from PyQt5.QtWidgets import QOpenGLWidget


def _heal_mesh_normals(vertices, faces, normals):
    """Upload-time cure: never feed all-zero normals into lighting shaders."""
    try:
        from .meshing import ensure_vertex_normals
        return ensure_vertex_normals(vertices, faces, normals)
    except Exception:
        n = len(vertices) if vertices is not None else 0
        if n <= 0:
            return np.zeros((0, 3), np.float32)
        return np.tile(np.array([0.0, 1.0, 0.0], np.float32), (n, 1))


QT_OPENGL_AVAILABLE = True

VERT_POINTS = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aColor;
uniform mat4 uMVP;
uniform float uPointSize;
out vec3 vColor;
out float vY;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = uPointSize;
    vColor = aColor;
    vY = aPos.y;
}
"""

FRAG_POINTS = """
#version 330 core
in vec3 vColor;
in float vY;
uniform int uColorMode;
uniform float uYMin;
uniform float uYMax;
out vec4 FragColor;
vec3 ramp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c1 = vec3(0.10, 0.24, 0.58);
    vec3 c2 = vec3(0.05, 0.66, 0.73);
    vec3 c3 = vec3(0.20, 0.78, 0.38);
    vec3 c4 = vec3(0.97, 0.78, 0.20);
    vec3 c5 = vec3(0.92, 0.25, 0.18);
    if (t < 0.25) return mix(c1, c2, t / 0.25);
    if (t < 0.50) return mix(c2, c3, (t - 0.25) / 0.25);
    if (t < 0.75) return mix(c3, c4, (t - 0.50) / 0.25);
    return mix(c4, c5, (t - 0.75) / 0.25);
}
void main() {
    vec2 p = gl_PointCoord - vec2(0.5);
    if (dot(p, p) > 0.25) discard;
    vec3 c = vColor;
    if (uColorMode == 1) {
        float t = (vY - uYMin) / max(uYMax - uYMin, 1e-6);
        c = ramp(t);
        c = mix(c, vec3(1.0), 0.06);
    }
    // 微弱的球面明暗，增强点云的体积感
    float shade = 0.82 + 0.30 * (0.5 - length(p));
    FragColor = vec4(c * shade, 1.0);
}
"""

VERT_MESH = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aColor;
layout(location=2) in vec3 aNormal;
uniform mat4 uMVP;
out vec3 vColor;
out vec3 vNormal;
out float vY;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    vColor = aColor;
    vNormal = aNormal;
    vY = aPos.y;
}
"""

FRAG_MESH = """
#version 330 core
in vec3 vColor;
in vec3 vNormal;
in float vY;
uniform int uColorMode;
uniform int uWire;
uniform float uYMin;
uniform float uYMax;
out vec4 FragColor;
vec3 ramp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c1 = vec3(0.10, 0.24, 0.58);
    vec3 c2 = vec3(0.05, 0.66, 0.73);
    vec3 c3 = vec3(0.20, 0.78, 0.38);
    vec3 c4 = vec3(0.97, 0.78, 0.20);
    vec3 c5 = vec3(0.92, 0.25, 0.18);
    if (t < 0.25) return mix(c1, c2, t / 0.25);
    if (t < 0.50) return mix(c2, c3, (t - 0.25) / 0.25);
    if (t < 0.75) return mix(c3, c4, (t - 0.50) / 0.25);
    return mix(c4, c5, (t - 0.75) / 0.25);
}
void main() {
    if (uWire == 1) {
        FragColor = vec4(0.06, 0.08, 0.11, 1.0);
        return;
    }
    vec3 base = vColor;
    if (uColorMode == 1) {
        float t = (vY - uYMin) / max(uYMax - uYMin, 1e-6);
        base = ramp(t);
    }
    float nlen = length(vNormal);
    vec3 N = nlen > 1e-6 ? vNormal / nlen : vec3(0.0, 1.0, 0.0);
    vec3 L = normalize(vec3(0.35, 0.82, 0.48));
    float ndl = abs(dot(N, L));
    float sky = 0.5 + 0.5 * clamp(N.y, -1.0, 1.0);
    float shade = 0.38 + 0.58 * ndl + 0.12 * sky;
    vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(dot(N, H), 0.0), 42.0) * 0.12;
    vec3 col = base * shade + vec3(spec);
    col = mix(col, base, 0.14);
    FragColor = vec4(pow(col, vec3(0.94)), 1.0);
}
"""

VERT_LINES = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aColor;
uniform mat4 uMVP;
out vec3 vColor;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    vColor = aColor;
}
"""

VERT_TEXTURE = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec2 aUV;
layout(location=2) in vec3 aNormal;
layout(location=3) in vec3 aColor;
uniform mat4 uMVP;
uniform int uFlipV;
out vec2 vUV;
out vec3 vNormal;
out vec3 vColor;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    // COLMAP 图集用左上原点；OpenMVS OBJ 用左下原点
    vUV = vec2(aUV.x, uFlipV == 1 ? 1.0 - aUV.y : aUV.y);
    vNormal = aNormal;
    vColor = aColor;
}
"""

FRAG_TEXTURE = """
#version 330 core
in vec2 vUV;
in vec3 vNormal;
in vec3 vColor;
uniform sampler2D uTex;
uniform int uWire;
out vec4 FragColor;
void main() {
    if (uWire == 1) {
        FragColor = vec4(0.06, 0.08, 0.11, 1.0);
        return;
    }
    vec3 tex = texture(uTex, vUV).rgb;
    // 图集里未被任何相机看到的 UV 区域是黑的；用顶点色兜底，避免模型出现大片黑洞
    float lum = max(max(tex.r, tex.g), tex.b);
    vec3 base = mix(tex, vColor, step(lum, 0.06));
    float nlen = length(vNormal);
    vec3 N = nlen > 1e-6 ? vNormal / nlen : vec3(0.0, 1.0, 0.0);
    vec3 L = normalize(vec3(0.35, 0.82, 0.48));
    float ndl = abs(dot(N, L));
    float sky = 0.5 + 0.5 * clamp(N.y, -1.0, 1.0);
    float shade = 0.74 + 0.24 * ndl + 0.06 * sky;
    FragColor = vec4(pow(base * shade, vec3(0.98)), 1.0);
}
"""

FRAG_LINES = """
#version 330 core
in vec3 vColor;
uniform float uAlpha;
out vec4 FragColor;
void main() {
    FragColor = vec4(vColor, uAlpha);
}
"""


def _make_program(vertex: str, fragment: str):
    from PyQt5.QtGui import QOpenGLShader, QOpenGLShaderProgram
    prog = QOpenGLShaderProgram()
    if not prog.addShaderFromSourceCode(QOpenGLShader.Vertex, vertex):
        raise RuntimeError("顶点着色器编译失败：" + prog.log())
    if not prog.addShaderFromSourceCode(QOpenGLShader.Fragment, fragment):
        raise RuntimeError("片元着色器编译失败：" + prog.log())
    if not prog.link():
        raise RuntimeError("着色器链接失败：" + prog.log())
    return prog


class GLViewer(QOpenGLWidget):
    """轻量点云 / 三角网格查看器。

    - 左键拖动：环绕
    - 右键拖动：平移
    - 滚轮：缩放
    - 双击：重置
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 380)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self._points = np.zeros((0, 3), np.float32)
        self._point_colors = np.zeros((0, 3), np.float32)
        self._points_n = np.zeros((0, 3), np.float32)
        self._scene_dirty = False
        self._mesh_v = np.zeros((0, 3), np.float32)
        self._mesh_v_n = np.zeros((0, 3), np.float32)
        self._mesh_c = np.zeros((0, 3), np.float32)
        self._mesh_n = np.zeros((0, 3), np.float32)
        self._mesh_t = np.zeros((0, 3), np.int32)
        self._mesh_uv = np.zeros((0, 2), np.float32)
        self._texture_path: Path | None = None
        self._tex_id = 0
        self._gl_texture = None
        self._tex_dirty = False
        self._texture_error = ""
        self._show_texture = True
        self._mesh_uv_flip = True
        self._cam_centers = np.zeros((0, 3), np.float32)
        self._cam_centers_n = np.zeros((0, 3), np.float32)
        self._cam_forwards = np.zeros((0, 3), np.float32)
        self._cam_ups = np.zeros((0, 3), np.float32)
        self._center = np.zeros(3, np.float32)
        self._radius = 1.0
        self._y_min, self._y_max = -0.5, 0.5
        self._distance = 2.9
        self._yaw = 38.0
        self._pitch = 18.0
        self._target = QVector3D(0, 0, 0)
        self._show_points = True
        self._show_mesh = True
        self._show_traj = False
        self._show_grid = True
        self._wireframe = False
        self._color_mode = 0
        self._point_size = 2.1
        self._programs = None
        self._point_vao = None
        self._point_vbo = None
        self._point_count = 0
        self._mesh_vao = None
        self._mesh_vbo = None
        self._mesh_ibo = None
        self._mesh_index_count = 0
        self._tex_vao = None
        self._tex_vbo = None
        self._tex_ibo = None
        self._tex_index_count = 0
        self._line_vao = None
        self._line_vbo = None
        self._grid_vao = None
        self._grid_vbo = None
        self._grid_count = 0
        self._traj_vao = None
        self._traj_vbo = None
        self._traj_count = 0
        self._last_pos = QPoint()
        self._drag_button = None
        self._gl_ok = False
        self._gl_error = ""
        self._auto_rotate = False
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(33)
        self._auto_timer.timeout.connect(self._rotate_tick)
        self._hint = "左键旋转 · 右键平移 · 滚轮缩放 · 双击复位"
        self.setToolTip(self._hint)

    # ------------------------------------------------------------------
    def set_scene(self, points=None, point_colors=None, mesh_vertices=None,
                  mesh_triangles=None, mesh_colors=None, mesh_normals=None,
                  cameras=None, mesh_uvs=None, mesh_texture=None,
                  mesh_uv_flip=True):
        pts = np.asarray(points, np.float32) if points is not None else np.zeros((0, 3), np.float32)
        cols = np.asarray(point_colors, np.uint8) if point_colors is not None else np.zeros((0, 3), np.uint8)
        if len(pts) > 0:
            self._points = pts
            self._point_colors = cols[:, :3].astype(np.float32) / 255.0
        else:
            self._points = np.zeros((0, 3), np.float32)
            self._point_colors = np.zeros((0, 3), np.float32)

        self._mesh_v = np.asarray(mesh_vertices, np.float32) if mesh_vertices is not None else np.zeros((0, 3), np.float32)
        self._mesh_t = np.asarray(mesh_triangles, np.int32) if mesh_triangles is not None else np.zeros((0, 3), np.int32)
        self._mesh_c = np.asarray(mesh_colors, np.uint8)[:, :3].astype(np.float32) / 255.0 if mesh_colors is not None and len(mesh_colors) else np.zeros((0, 3), np.float32)
        self._mesh_n = np.asarray(mesh_normals, np.float32) if mesh_normals is not None else np.zeros((0, 3), np.float32)
        if mesh_uvs is not None and len(mesh_uvs) == len(self._mesh_v):
            self._mesh_uv = np.asarray(mesh_uvs, np.float32)
        else:
            self._mesh_uv = np.zeros((0, 2), np.float32)
        self._mesh_uv_flip = bool(mesh_uv_flip)
        new_tex = Path(mesh_texture) if mesh_texture and Path(mesh_texture).exists() else None
        if new_tex != self._texture_path:
            self._texture_path = new_tex
            self._tex_dirty = True
            self._texture_error = ""
        elif new_tex is not None and (self._tex_id == 0 or self._tex_dirty):
            # 同路径但上次 GPU 上传失败时，允许重新上传
            self._tex_dirty = True
        if cameras is not None and len(cameras):
            self._cam_centers = np.asarray(cameras.get("centers", []), np.float32)
            self._cam_forwards = np.asarray(cameras.get("forwards", []), np.float32)
            self._cam_ups = np.asarray(cameras.get("ups", []), np.float32)
        else:
            self._cam_centers = np.zeros((0, 3), np.float32)
            self._cam_forwards = np.zeros((0, 3), np.float32)
            self._cam_ups = np.zeros((0, 3), np.float32)

        self._normalize_scene()
        self._scene_dirty = True
        if self._gl_ok and self.isValid():
            # 历史成果切换时，QFileDialog 返回后 GL context 通常不是 current。
            # 直接重建 VAO/VBO 在部分驱动上会崩溃，必须先 makeCurrent。
            try:
                self.makeCurrent()
                try:
                    self._upload_scene()
                    self._scene_dirty = False
                finally:
                    self.doneCurrent()
            except Exception:
                # 上下文暂时不可用时，保留 CPU 数组；paintGL 前会重新上传
                pass
        self._reset_camera()
        self.update()

    def clear_scene(self):
        self.set_scene()

    def _normalize_scene(self):
        # 有纹理网格时按网格取景（点云外延会明显大于主体）；
        # 否则按点云取景，只有网格时按网格。
        if len(self._mesh_v) and len(self._mesh_uv) == len(self._mesh_v):
            basis = self._mesh_v
        elif len(self._points):
            basis = self._points
        else:
            basis = self._mesh_v
        if not len(basis):
            self._center = np.zeros(3, np.float32)
            self._radius = 1.0
            self._y_min, self._y_max = -0.5, 0.5
            self._points_n = np.zeros((0, 3), np.float32)
            self._mesh_v_n = np.zeros((0, 3), np.float32)
            self._cam_centers_n = np.zeros((0, 3), np.float32)
            return
        lo = np.percentile(basis, 2.0, axis=0)
        hi = np.percentile(basis, 98.0, axis=0)
        self._center = ((lo + hi) * 0.5).astype(np.float32)
        extent = float(np.max(hi - lo))
        self._radius = max(extent * 0.5, 1e-6)
        ylo, yhi = np.percentile(basis[:, 1], [2.0, 98.0])
        self._y_min = float((ylo - self._center[1]) / self._radius)
        self._y_max = float((yhi - self._center[1]) / self._radius)

        def norm(a):
            if not len(a):
                return np.zeros((0, 3), np.float32)
            return ((a - self._center) / self._radius).astype(np.float32)

        self._points_n = norm(self._points)
        self._mesh_v_n = norm(self._mesh_v)
        self._cam_centers_n = norm(self._cam_centers)

    def _reset_camera(self):
        self._target = QVector3D(0, 0, 0)
        self._distance = 2.35
        self._yaw = 38.0
        self._pitch = 18.0
        self.update()

    # ------------------------------------------------------------------
    def initializeGL(self):
        try:
            GL.glClearColor(0.035, 0.045, 0.060, 1.0)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glEnable(GL.GL_MULTISAMPLE)
            self._programs = {
                "points": _make_program(VERT_POINTS, FRAG_POINTS),
                "mesh": _make_program(VERT_MESH, FRAG_MESH),
                "texture": _make_program(VERT_TEXTURE, FRAG_TEXTURE),
                "lines": _make_program(VERT_LINES, FRAG_LINES),
            }
            self._gl_ok = True
            self._gl_error = ""
            try:
                self._upload_scene()
                self._scene_dirty = False
            except Exception as scene_exc:
                # 着色器已就绪时，空场景/纹理上传失败不应永久关掉 GL
                import traceback
                traceback.print_exc()
                self._scene_dirty = True
                if self._texture_path is not None and not self._tex_id:
                    self._texture_error = self._texture_error or str(scene_exc)
        except Exception as exc:
            self._gl_ok = False
            self._gl_error = str(exc)

    def _new_vbo(self):
        from PyQt5.QtGui import QOpenGLBuffer
        buf = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        buf.create()
        buf.setUsagePattern(QOpenGLBuffer.StaticDraw)
        return buf

    def _new_vao(self):
        from PyQt5.QtGui import QOpenGLVertexArrayObject
        vao = QOpenGLVertexArrayObject()
        vao.create()
        return vao

    def _destroy_gl_buffers(self):
        """Release old VAO/VBOs before a history/scene switch.

        Re-uploading without destroying the previous objects leaks driver
        resources; on some drivers the old QOpenGLBuffer is later released
        without a current context, which can crash when switching results.
        """
        for va in ("_point_vao", "_mesh_vao", "_tex_vao", "_line_vao",
                   "_traj_vao", "_grid_vao"):
            obj = getattr(self, va, None)
            if obj is not None:
                try:
                    obj.destroy()
                except Exception:
                    pass
                setattr(self, va, None)
        for buf in ("_point_vbo", "_mesh_vbo", "_mesh_ibo", "_tex_vbo",
                    "_tex_ibo", "_line_vbo", "_traj_vbo", "_grid_vbo"):
            obj = getattr(self, buf, None)
            if obj is not None:
                try:
                    obj.destroy()
                except Exception:
                    pass
                setattr(self, buf, None)
        self._point_count = 0
        self._mesh_index_count = 0
        self._tex_index_count = 0
        self._traj_count = 0
        self._grid_count = 0
        if self._tex_id:
            try:
                if self._gl_texture is not None:
                    self._gl_texture.destroy()
            except Exception:
                pass
            self._gl_texture = None
            self._tex_id = 0

    def _upload_scene(self):
        from PyQt5.QtGui import QOpenGLBuffer
        self._destroy_gl_buffers()
        # points
        if len(self._points_n):
            self._point_vao = self._new_vao()
            self._point_vao.bind()
            self._point_vbo = self._new_vbo()
            self._point_vbo.bind()
            data = np.concatenate([self._points_n, self._point_colors], 1).astype(np.float32)
            self._point_vbo.allocate(data.tobytes(), data.nbytes)
            stride = 6 * 4
            prog = self._programs["points"]
            prog.bind()
            prog.enableAttributeArray(0)
            prog.setAttributeBuffer(0, GL.GL_FLOAT, 0, 3, stride)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(1, GL.GL_FLOAT, 3 * 4, 3, stride)
            prog.release()
            self._point_vbo.release()
            self._point_vao.release()
            self._point_count = len(data)
        else:
            self._point_count = 0

        # mesh (indexed)
        if len(self._mesh_v_n) and len(self._mesh_t):
            n = len(self._mesh_v_n)
            normals = _heal_mesh_normals(self._mesh_v_n, self._mesh_t, self._mesh_n)
            if len(normals) != n:
                normals = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (n, 1))
            data = np.concatenate([self._mesh_v_n, self._mesh_c, normals], 1).astype(np.float32)
            self._mesh_vao = self._new_vao()
            self._mesh_vao.bind()
            self._mesh_vbo = self._new_vbo()
            self._mesh_vbo.bind()
            self._mesh_vbo.allocate(data.tobytes(), data.nbytes)
            self._mesh_ibo = QOpenGLBuffer(QOpenGLBuffer.IndexBuffer)
            self._mesh_ibo.create()
            self._mesh_ibo.bind()
            idx = self._mesh_t.reshape(-1).astype(np.uint32)
            self._mesh_ibo.allocate(idx.tobytes(), idx.nbytes)
            stride = 9 * 4
            prog = self._programs["mesh"]
            prog.bind()
            prog.enableAttributeArray(0)
            prog.setAttributeBuffer(0, GL.GL_FLOAT, 0, 3, stride)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(1, GL.GL_FLOAT, 3 * 4, 3, stride)
            prog.enableAttributeArray(2)
            prog.setAttributeBuffer(2, GL.GL_FLOAT, 6 * 4, 3, stride)
            prog.release()
            self._mesh_vao.release()
            self._mesh_vbo.release()
            self._mesh_ibo.release()
            self._mesh_index_count = len(idx)
        else:
            self._mesh_index_count = 0

        # textured mesh (indexed, UV)
        if (len(self._mesh_uv) == len(self._mesh_v_n) and self._mesh_index_count
                and self._texture_path is not None):
            n = len(self._mesh_v_n)
            normals = _heal_mesh_normals(self._mesh_v_n, self._mesh_t, self._mesh_n)
            if len(normals) != n:
                normals = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (n, 1))
            data = np.concatenate([self._mesh_v_n, self._mesh_uv, normals,
                                   self._mesh_c], 1).astype(np.float32)
            self._tex_vao = self._new_vao()
            self._tex_vao.bind()
            self._tex_vbo = self._new_vbo()
            self._tex_vbo.bind()
            self._tex_vbo.allocate(data.tobytes(), data.nbytes)
            self._tex_ibo = QOpenGLBuffer(QOpenGLBuffer.IndexBuffer)
            self._tex_ibo.create()
            self._tex_ibo.bind()
            idx = self._mesh_t.reshape(-1).astype(np.uint32)
            self._tex_ibo.allocate(idx.tobytes(), idx.nbytes)
            stride = 11 * 4
            prog = self._programs["texture"]
            prog.bind()
            prog.enableAttributeArray(0)
            prog.setAttributeBuffer(0, GL.GL_FLOAT, 0, 3, stride)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(1, GL.GL_FLOAT, 3 * 4, 2, stride)
            prog.enableAttributeArray(2)
            prog.setAttributeBuffer(2, GL.GL_FLOAT, 5 * 4, 3, stride)
            prog.enableAttributeArray(3)
            prog.setAttributeBuffer(3, GL.GL_FLOAT, 8 * 4, 3, stride)
            prog.release()
            self._tex_vao.release()
            self._tex_vbo.release()
            self._tex_ibo.release()
            self._tex_index_count = len(idx)
            if self._tex_id == 0 or self._tex_dirty:
                try:
                    self._upload_texture()
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    self._tex_id = 0
                    if not self._texture_error:
                        self._texture_error = str(exc) or "GPU 上传失败"
        else:
            self._tex_index_count = 0

        self._build_lines()

    def _max_texture_side(self) -> int:
        """最长边上限：驱动 GL_MAX_TEXTURE_SIZE 与 4096 取较小者。"""
        limit = 4096
        try:
            val = GL.glGetIntegerv(GL.GL_MAX_TEXTURE_SIZE)
            if isinstance(val, (list, tuple)):
                val = val[0]
            gl_max = int(val)
            if gl_max > 0:
                limit = min(limit, gl_max)
        except Exception:
            pass
        return max(64, limit)

    def _load_texture_qimage(self):
        """Pillow 读图 → RGBA → 最长边压到上限 → QImage(Format_RGBA8888)。"""
        from PyQt5.QtGui import QImage
        from PIL import Image as PILImage

        path = Path(self._texture_path)
        if not path.exists():
            raise RuntimeError(f"文件不存在：{path.name}")
        with PILImage.open(path) as im0:
            im = im0.convert("RGBA")
            src_w, src_h = im.size
            if src_w < 1 or src_h < 1:
                raise RuntimeError(f"纹理尺寸无效：{src_w}×{src_h}")
            max_side = self._max_texture_side()
            if max(src_w, src_h) > max_side:
                scale = max_side / float(max(src_w, src_h))
                nw = max(1, int(round(src_w * scale)))
                nh = max(1, int(round(src_h * scale)))
                resample = getattr(
                    getattr(PILImage, "Resampling", PILImage),
                    "LANCZOS",
                    PILImage.LANCZOS,
                )
                im = im.resize((nw, nh), resample)
            w, h = im.size
            rgba = im.tobytes("raw", "RGBA")
        qimg = QImage(rgba, w, h, w * 4, QImage.Format_RGBA8888)
        if qimg.isNull():
            raise RuntimeError("QImage 转换失败（空图）")
        # 深拷贝，避免底层 buffer 被 Python GC 掉
        qimg = qimg.copy()
        if qimg.isNull() or qimg.width() < 1 or qimg.height() < 1:
            raise RuntimeError("QImage copy 后为空")
        return qimg

    def _upload_texture(self):
        """Pillow 缩放 RGBA → QOpenGLTexture（不生成 mipmap）→ create/bind 后再取 textureId。"""
        self._texture_error = ""
        if self._texture_path is None:
            self._tex_id = 0
            self._texture_error = "无纹理路径"
            return
        from PyQt5.QtGui import QOpenGLTexture

        try:
            qimg = self._load_texture_qimage()
        except Exception as exc:
            self._tex_id = 0
            self._texture_error = str(exc) or "读图失败"
            raise

        if self._gl_texture is not None:
            try:
                self._gl_texture.destroy()
            except Exception:
                pass
            self._gl_texture = None
        self._tex_id = 0

        w, h = qimg.width(), qimg.height()
        tex = QOpenGLTexture(QOpenGLTexture.Target2D)
        tex.setFormat(QOpenGLTexture.RGBA8_UNorm)
        tex.setSize(w, h)
        tex.setMipLevels(1)
        tex.setAutoMipMapGenerationEnabled(False)
        tex.setMinificationFilter(QOpenGLTexture.Linear)
        tex.setMagnificationFilter(QOpenGLTexture.Linear)
        tex.setWrapMode(QOpenGLTexture.ClampToEdge)
        if not tex.create():
            self._texture_error = "QOpenGLTexture.create() 失败"
            raise RuntimeError(self._texture_error)
        try:
            try:
                tex.setData(qimg, QOpenGLTexture.DontGenerateMipMaps)
            except TypeError:
                tex.setData(qimg)
        except Exception as exc:
            try:
                tex.destroy()
            except Exception:
                pass
            self._texture_error = f"setData 失败：{exc}"
            raise RuntimeError(self._texture_error) from exc

        tid = int(tex.textureId())
        if tid <= 0:
            try:
                tex.destroy()
            except Exception:
                pass
            self._texture_error = "textureId 为 0（未创建成功）"
            raise RuntimeError(self._texture_error)

        try:
            tex.bind()
            tex.release()
        except Exception as exc:
            try:
                tex.destroy()
            except Exception:
                pass
            self._texture_error = f"bind 失败：{exc}"
            raise RuntimeError(self._texture_error) from exc

        self._gl_texture = tex
        self._tex_id = tid
        self._tex_dirty = False
        self._texture_error = ""

    def _build_lines(self):
        # 相机轨迹与视锥
        segs = []
        cols = []
        if len(self._cam_centers_n) >= 1:
            c = self._cam_centers_n
            for i in range(len(c) - 1):
                segs.extend([c[i], c[i + 1]])
                cols.extend([[0.15, 0.85, 0.92], [0.15, 0.85, 0.92]])
            if len(c) > 2:
                segs.extend([c[-1], c[0]])
                cols.extend([[0.1, 0.45, 0.55], [0.1, 0.45, 0.55]])
            fs = self._cam_forwards
            us = self._cam_ups
            for i in range(len(c)):
                f = fs[i] if i < len(fs) else np.array([0, 0, 1], np.float32)
                u = us[i] if i < len(us) else np.array([0, 1, 0], np.float32)
                nf = np.linalg.norm(f)
                nu = np.linalg.norm(u)
                if nf < 1e-6 or nu < 1e-6:
                    continue
                f = f / nf
                u = u / nu
                r = np.cross(f, u)
                rn = np.linalg.norm(r)
                if rn < 1e-6:
                    continue
                r = r / rn
                # 相机位置归一化后，视锥尺寸依据场景半径
                d = 0.075
                w = 0.030
                h = 0.022
                p0 = c[i]
                p1 = p0 + f * d + r * w + u * h
                p2 = p0 + f * d - r * w + u * h
                p3 = p0 + f * d - r * w - u * h
                p4 = p0 + f * d + r * w - u * h
                for a, b in [(p0, p1), (p0, p2), (p0, p3), (p0, p4),
                             (p1, p2), (p2, p3), (p3, p4), (p4, p1)]:
                    segs.extend([a, b])
                    cols.extend([[0.25, 0.55, 0.62], [0.25, 0.55, 0.62]])
        if segs:
            data = np.concatenate([np.asarray(segs, np.float32), np.asarray(cols, np.float32)], 1)
            self._traj_vao = self._new_vao()
            self._traj_vao.bind()
            self._traj_vbo = self._new_vbo()
            self._traj_vbo.bind()
            self._traj_vbo.allocate(data.tobytes(), data.nbytes)
            prog = self._programs["lines"]
            prog.bind()
            prog.enableAttributeArray(0)
            prog.setAttributeBuffer(0, GL.GL_FLOAT, 0, 3, 6 * 4)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(1, GL.GL_FLOAT, 3 * 4, 3, 6 * 4)
            prog.release()
            self._traj_vbo.release()
            self._traj_vao.release()
            self._traj_count = len(data)
        else:
            self._traj_count = 0

        # 地面网格（世界 Y 为向上；范围略大于模型）
        n = 14
        ext = 1.35
        y = self._y_min - 0.01
        verts = []
        col = np.array([0.14, 0.17, 0.22], np.float32)
        for i in range(-n, n + 1):
            t = ext * i / n
            verts.extend([[t, y, -ext], [t, y, ext]])
            verts.extend([[-ext, y, t], [ext, y, t]])
        colors = np.tile(col, (len(verts), 1))
        if verts:
            data = np.concatenate([np.asarray(verts, np.float32), colors], 1)
            self._grid_vao = self._new_vao()
            self._grid_vao.bind()
            self._grid_vbo = self._new_vbo()
            self._grid_vbo.bind()
            self._grid_vbo.allocate(data.tobytes(), data.nbytes)
            prog = self._programs["lines"]
            prog.bind()
            prog.enableAttributeArray(0)
            prog.setAttributeBuffer(0, GL.GL_FLOAT, 0, 3, 6 * 4)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(1, GL.GL_FLOAT, 3 * 4, 3, 6 * 4)
            prog.release()
            self._grid_vbo.release()
            self._grid_vao.release()
            self._grid_count = len(data)
        else:
            self._grid_count = 0

    # ------------------------------------------------------------------
    def _view_matrix(self) -> QMatrix4x4:
        yaw = math.radians(self._yaw)
        pitch = math.radians(self._pitch)
        eye = QVector3D(
            self._target.x() + self._distance * math.cos(pitch) * math.sin(yaw),
            self._target.y() + self._distance * math.sin(pitch),
            self._target.z() + self._distance * math.cos(pitch) * math.cos(yaw),
        )
        view = QMatrix4x4()
        view.lookAt(eye, self._target, QVector3D(0, 1, 0))
        return view

    def _mvp(self) -> QMatrix4x4:
        proj = QMatrix4x4()
        aspect = max(0.1, self.width() / max(1, self.height()))
        proj.perspective(40.0, aspect, 0.01, 100.0)
        return proj * self._view_matrix()

    def paintGL(self):
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self._gl_ok or self._programs is None:
            return
        if self._scene_dirty:
            try:
                self._upload_scene()
                self._scene_dirty = False
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._scene_dirty = False
                if self._texture_path is not None and not self._tex_id:
                    if not self._texture_error:
                        self._texture_error = f"场景上传失败：{exc}"
        mvp = self._mvp()
        dpr = self.devicePixelRatioF()

        # 地面网格
        if self._show_grid and self._grid_count:
            prog = self._programs["lines"]
            prog.bind()
            prog.setUniformValue("uMVP", mvp)
            prog.setUniformValue("uAlpha", 0.42)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            self._grid_vao.bind()
            GL.glDrawArrays(GL.GL_LINES, 0, self._grid_count)
            self._grid_vao.release()
            GL.glDisable(GL.GL_BLEND)
            prog.release()

        # 相机轨迹
        if self._show_traj and self._traj_count:
            prog = self._programs["lines"]
            prog.bind()
            prog.setUniformValue("uMVP", mvp)
            prog.setUniformValue("uAlpha", 0.78)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            self._traj_vao.bind()
            GL.glDrawArrays(GL.GL_LINES, 0, self._traj_count)
            self._traj_vao.release()
            GL.glDisable(GL.GL_BLEND)
            prog.release()

        # 网格（优先真实纹理，其次顶点色）
        if self._show_mesh and self._tex_index_count and self._tex_id and self._show_texture:
            prog = self._programs["texture"]
            prog.bind()
            prog.setUniformValue("uMVP", mvp)
            prog.setUniformValue("uTex", 0)
            prog.setUniformValue("uWire", 0)
            prog.setUniformValue("uFlipV", 1 if self._mesh_uv_flip else 0)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            if self._gl_texture is not None:
                self._gl_texture.bind(0)
            self._tex_vao.bind()
            GL.glDrawElements(GL.GL_TRIANGLES, self._tex_index_count,
                              GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
            if self._wireframe:
                GL.glEnable(GL.GL_POLYGON_OFFSET_LINE)
                GL.glPolygonOffset(-1.0, -1.0)
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
                prog.setUniformValue("uWire", 1)
                GL.glDrawElements(GL.GL_TRIANGLES, self._tex_index_count,
                                  GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
                GL.glDisable(GL.GL_POLYGON_OFFSET_LINE)
            self._tex_vao.release()
            if self._gl_texture is not None:
                self._gl_texture.release(0)
            prog.release()
        elif self._show_mesh and self._mesh_index_count:
            prog = self._programs["mesh"]
            prog.bind()
            prog.setUniformValue("uMVP", mvp)
            prog.setUniformValue("uColorMode", int(self._color_mode))
            prog.setUniformValue("uWire", 0)
            prog.setUniformValue("uYMin", float(self._y_min))
            prog.setUniformValue("uYMax", float(self._y_max))
            self._mesh_vao.bind()
            GL.glDrawElements(GL.GL_TRIANGLES, self._mesh_index_count,
                              GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
            if self._wireframe:
                GL.glEnable(GL.GL_POLYGON_OFFSET_LINE)
                GL.glPolygonOffset(-1.0, -1.0)
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
                prog.setUniformValue("uWire", 1)
                GL.glDrawElements(GL.GL_TRIANGLES, self._mesh_index_count,
                                  GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
                GL.glDisable(GL.GL_POLYGON_OFFSET_LINE)
            self._mesh_vao.release()
            prog.release()

        # 点云
        if self._show_points and self._point_count:
            prog = self._programs["points"]
            prog.bind()
            prog.setUniformValue("uMVP", mvp)
            prog.setUniformValue("uColorMode", int(self._color_mode))
            prog.setUniformValue("uYMin", float(self._y_min))
            prog.setUniformValue("uYMax", float(self._y_max))
            prog.setUniformValue("uPointSize", float(self._point_size * dpr))
            self._point_vao.bind()
            GL.glDrawArrays(GL.GL_POINTS, 0, self._point_count)
            self._point_vao.release()
            prog.release()

    # ------------------------------------------------------------------
    def mousePressEvent(self, event):
        self._last_pos = event.pos()
        if event.button() == Qt.LeftButton:
            self._drag_button = "orbit"
        elif event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._drag_button = "pan"
        event.accept()

    def mouseReleaseEvent(self, event):
        self._drag_button = None
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_button is None:
            return
        dx = event.x() - self._last_pos.x()
        dy = event.y() - self._last_pos.y()
        self._last_pos = event.pos()
        if self._drag_button == "orbit":
            self._yaw -= dx * 0.35
            self._pitch = max(-88.0, min(88.0, self._pitch + dy * 0.35))
        else:
            # 屏幕空间平移
            yaw = math.radians(self._yaw)
            pitch = math.radians(self._pitch)
            forward = QVector3D(-math.cos(pitch) * math.sin(yaw),
                                -math.sin(pitch),
                                -math.cos(pitch) * math.cos(yaw))
            up_world = QVector3D(0, 1, 0)
            right = QVector3D.crossProduct(forward, up_world)
            if right.length() < 1e-6:
                right = QVector3D(1, 0, 0)
            right.normalize()
            up = QVector3D.crossProduct(right, forward).normalized()
            scale = self._distance / max(200.0, self.height()) * 1.6
            self._target -= right * (dx * scale)
            self._target += up * (dy * scale)
        self.update()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        factor = math.exp(-delta / 120.0 * 0.14)
        self._distance = max(0.25, min(18.0, self._distance * factor))
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self._reset_camera()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_R:
            self._reset_camera()
        elif event.key() == Qt.Key_1:
            self.set_view("front")
        elif event.key() == Qt.Key_2:
            self.set_view("side")
        elif event.key() == Qt.Key_3:
            self.set_view("top")
        elif event.key() == Qt.Key_4:
            self.set_view("iso")
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------
    def set_view(self, preset: str):
        if preset == "front":
            self._yaw, self._pitch = 0.0, 6.0
        elif preset == "side":
            self._yaw, self._pitch = 90.0, 6.0
        elif preset == "top":
            self._yaw, self._pitch = 0.0, 88.0
        else:
            self._yaw, self._pitch = 38.0, 18.0
        self._distance = 2.65
        self._target = QVector3D(0, 0, 0)
        self.update()

    def set_show_points(self, on: bool):
        self._show_points = bool(on)
        self.update()

    def set_show_mesh(self, on: bool):
        self._show_mesh = bool(on)
        self.update()

    def set_show_texture(self, on: bool):
        self._show_texture = bool(on)
        self.update()

    def set_show_trajectory(self, on: bool):
        self._show_traj = bool(on)
        self.update()

    def set_show_grid(self, on: bool):
        self._show_grid = bool(on)
        self.update()

    def set_wireframe(self, on: bool):
        self._wireframe = bool(on)
        self.update()

    def set_color_mode(self, mode: int):
        self._color_mode = int(mode)
        self.update()

    def set_point_size(self, size: float):
        self._point_size = max(0.5, min(8.0, float(size)))
        self.update()

    def set_auto_rotate(self, on: bool):
        self._auto_rotate = bool(on)
        if on:
            self._auto_timer.start()
        else:
            self._auto_timer.stop()

    def _rotate_tick(self):
        if self._auto_rotate:
            self._yaw += 0.45
            self.update()

    def has_mesh(self) -> bool:
        return self._mesh_index_count > 0

    def has_texture(self) -> bool:
        return bool(self._tex_index_count and self._tex_id)

    def texture_error(self) -> str:
        """GPU 纹理上传失败原因；成功时为空串。"""
        return str(self._texture_error or "")

    def ensure_texture_uploaded(self) -> bool:
        """在当前 GL 上下文中强制尝试上传纹理。成功返回 True。"""
        if self._texture_path is None:
            return False
        if self._tex_id and not self._tex_dirty and self._gl_texture is not None:
            return True
        try:
            self._upload_texture()
            return bool(self._tex_id)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self._tex_id = 0
            if not self._texture_error:
                self._texture_error = str(exc) or "GPU 上传失败"
            return False

    def has_points(self) -> bool:
        return self._point_count > 0

    def screenshot(self, path: str | Path):
        img = self.grabFramebuffer()
        img.save(str(path))



