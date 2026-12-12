# -*- coding: utf-8 -*-
"""odmplan — ODM 风格无人机影像三维建模工作台（PyQt5）。

运行：
    run_app.bat
或（已配置环境）：
    python app.py

界面与 ``test`` 工程保持一致的三栏结构，只保留“影像文件夹 -> 三维模型”一条主链路；
另外增加 ODM 风格的正射影像 / DSM / PDF 报告入口。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
RECON_SITE = Path(r"D:\anaconda\envs\recon\Lib\site-packages")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _bootstrap_vendor():
    """优先使用本工程 vendor/OpenGL；没有则复用同级 test/vendor。"""
    try:
        import OpenGL  # noqa: F401
        return
    except Exception:
        pass
    for base in (ROOT / "vendor", WORKSPACE / "test" / "vendor"):
        if base.is_dir():
            sys.path.insert(0, str(base))
            return


_bootstrap_vendor()
if RECON_SITE.is_dir() and str(RECON_SITE) not in sys.path:
    sys.path.append(str(RECON_SITE))


def _preload_open3d():
    """Open3D 自带一套 Qt5 运行时，必须先于 PyQt5 加载。

    先 import PyQt5 再 import open3d 会抛
    ``ImportError: DLL load failed while importing pybind``（Qt5Core 冲突），
    后续 ``import open3d`` 也都拿不到模块。这里在导入 PyQt5 之前先把它拉起来，
    失败也不阻断启动，由 ``_check_environment()`` 给出明确提示。
    """
    try:
        import open3d  # noqa: F401
    except Exception:
        pass


_preload_open3d()

import numpy as np                      # noqa: E402
from PIL import Image                   # noqa: E402
from PyQt5.QtCore import (QEvent, QObject, QPoint, QProcess, QProcessEnvironment,  # noqa: E402
                          QSettings, QSize, Qt, QTimer, pyqtSignal, pyqtSlot)
from PyQt5.QtGui import (QColor, QFont, QFontMetrics, QIcon, QImage, QPainter,  # noqa: E402
                         QPen, QPixmap, QSurfaceFormat)
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox,  # noqa: E402
                             QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                             QLabel, QLineEdit, QMainWindow, QMessageBox,
                             QPlainTextEdit, QProgressBar, QPushButton,
                             QScrollArea, QSizePolicy, QSpinBox, QStackedWidget,
                             QToolButton, QVBoxLayout, QWidget)

from odmcompat import options as odm_options          # noqa: E402
from odmcompat import project as odm_project          # noqa: E402
from recon.config import Settings  # noqa: E402
from recon.cuda_colmap import colmap_info, find_colmap   # noqa: E402
from recon.openmvs_mvs import find_openmvs               # noqa: E402
from recon.gpu_utils import probe_gpu                    # noqa: E402
from recon.viewer import GLViewer                        # noqa: E402

APP_NAME = "odmplan"
APP_TITLE = "odmplan · ODM 风格无人机影像三维建模"


def _app_version() -> str:
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").splitlines()[0].strip()
    except Exception:
        return "1.0.0"


VERSION = _app_version()
STAGE_TITLES = ["准备", "筛选", "空三", "稠密", "网格", "正射", "导出"]
WEIGHTS = [0.03, 0.05, 0.18, 0.44, 0.19, 0.06, 0.05]
DEFAULT_OUTPUT = ROOT / "output"

def _resolve_output_root(path, *, prefer_project_default: bool = False) -> Path:
    """Normalize output dir relative to project ROOT, never process cwd.

    prefer_project_default=True (settings restore): if the saved path is outside
    this project ROOT, fall back to ROOT/output so leftover QSettings from an old
    copy under Downloads cannot hijack writes.
    """
    default = (ROOT / "output").resolve()
    if path is None or str(path).strip() == "":
        default.mkdir(parents=True, exist_ok=True)
        return default
    p = Path(str(path))
    if not p.is_absolute():
        p = (ROOT / p).resolve()
    else:
        try:
            p = p.resolve()
        except OSError:
            default.mkdir(parents=True, exist_ok=True)
            return default
    if prefer_project_default:
        try:
            p.relative_to(ROOT.resolve())
        except ValueError:
            default.mkdir(parents=True, exist_ok=True)
            return default
    try:
        if p.exists() and p.is_dir():
            return p
        if p == default or default in p.parents or p.parent == ROOT.resolve():
            p.mkdir(parents=True, exist_ok=True)
            return p
    except OSError:
        pass
    default.mkdir(parents=True, exist_ok=True)
    return default

CACHE_DIR = ROOT / ".odmplan_cache"


# ----------------------------------------------------------------------
# 默认数据集：直接复用同级 三维建模/ 中的影像，不复制原始数据
# ----------------------------------------------------------------------
def _count_images(folder: Path) -> int:
    try:
        return sum(1 for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    except Exception:
        return 0


def default_image_dir() -> Path | None:
    base = WORKSPACE / "三维建模"
    if not base.is_dir():
        return None
    preferred = base / "正常图片"
    if preferred.is_dir() and _count_images(preferred) >= 6:
        return preferred
    for cand in sorted(base.iterdir()):
        if cand.is_dir() and _count_images(cand) >= 6:
            return cand
    return None


# ----------------------------------------------------------------------
# 通用控件
# ----------------------------------------------------------------------
class ScaledImageLabel(QLabel):
    """按可用宽度缩放图片的 QLabel。"""

    def __init__(self, parent=None, placeholder: str = "运行重建后，这里会显示成果预览"):
        super().__init__(parent)
        self._pix = None
        self._placeholder = placeholder
        self.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        self.setMinimumHeight(240)
        self.set_image(None)

    def set_image(self, path: str | Path | None):
        if not path or not Path(path).exists():
            self._pix = None
            self.setText(self._placeholder)
            self.setStyleSheet("color:#697386; background:#0b0f17; border-radius:10px; padding:40px;")
            return
        pix = QPixmap(str(path))
        self._pix = pix if not pix.isNull() else None
        if self._pix is None:
            self.setText("无法读取预览图")
            return
        self.setStyleSheet("background:#0b0f17; border-radius:10px;")
        self._rescale()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self):
        if self._pix is None:
            return
        w = max(320, self.width() - 24)
        pix = self._pix.scaledToWidth(w, Qt.SmoothTransformation)
        self.setPixmap(pix)
        self.setMinimumHeight(pix.height() + 8)


class StageChip(QFrame):
    def __init__(self, index: int, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("stageChip")
        self.setProperty("state", "pending")
        self.setFixedHeight(52)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(9, 7, 9, 7)
        lay.setSpacing(7)
        self.index = index
        self.num = QLabel(str(index + 1))
        self.num.setObjectName("stageNum")
        self.num.setAlignment(Qt.AlignCenter)
        self.num.setFixedSize(24, 24)
        lay.addWidget(self.num)
        col = QVBoxLayout()
        col.setSpacing(1)
        self.title = QLabel(title)
        self.title.setObjectName("stageTitle")
        self.sub = QLabel("等待")
        self.sub.setObjectName("stageSub")
        col.addWidget(self.title)
        col.addWidget(self.sub)
        lay.addLayout(col, 1)
        self.state = "pending"

    def set_state(self, state: str, subtitle: str = ""):
        self.state = state
        self.setProperty("state", state)
        if state == "active":
            self.num.setText("●")
            self.sub.setText(subtitle or "进行中")
        elif state == "done":
            self.num.setText("✓")
            self.sub.setText(subtitle or "完成")
        elif state == "error":
            self.num.setText("×")
            self.sub.setText(subtitle or "失败")
        elif state == "skipped":
            self.num.setText("–")
            self.sub.setText(subtitle or "跳过")
        else:
            self.num.setText(str(self.index + 1))
            self.sub.setText(subtitle or "等待")
        for w in (self, self.num, self.title, self.sub):
            w.style().unpolish(w)
            w.style().polish(w)
            w.update()
        self.update()


class DropArea(QFrame):
    file_dropped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("dropArea")
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(172)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(6)
        self.thumb = QLabel("拖入无人机影像文件夹\n或点击选择")
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setMinimumHeight(98)
        self.thumb.setStyleSheet(
            "QLabel {background:#0a0e15; border-radius:8px; color:#6b768a;"
            "font-size:12px; border:1px solid #1b2332;}")
        lay.addWidget(self.thumb, 1)
        self.name = QLabel("尚未选择影像文件夹")
        self.name.setObjectName("fileName")
        self.name.setWordWrap(False)
        lay.addWidget(self.name)
        self.meta = QLabel("自动识别 DJI 双光：`_V` 可见光参与建模，`_T` 热红外自动忽略")
        self.meta.setObjectName("fileMeta")
        self.meta.setWordWrap(True)
        lay.addWidget(self.meta)
        self.clicked_callback = None

    def set_folder(self, folder: str | Path | None, count: int = 0,
                   summary: str = "", first_image: str | Path | None = None):
        if not folder:
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("拖入无人机影像文件夹\n或点击选择")
            self.name.setText("尚未选择影像文件夹")
            self.meta.setText("自动识别 DJI 双光：`_V` 可见光参与建模，`_T` 热红外自动忽略")
            return
        folder = Path(folder)
        full = f"{folder.name}  ·  {count} 张可见光"
        self.name.setToolTip(str(folder))
        self.name.setText(QFontMetrics(self.name.font()).elidedText(
            full, Qt.ElideMiddle, 322))
        self.meta.setText(summary)
        self.thumb.setPixmap(QPixmap())
        self.thumb.setText("影像文件夹")
        if first_image:
            try:
                with Image.open(first_image) as im:
                    im = im.convert("RGB")
                    im.thumbnail((620, 300), Image.Resampling.LANCZOS)
                    data = im.tobytes("raw", "RGB")
                    qimg = QImage(data, im.width, im.height, 3 * im.width,
                                  QImage.Format_RGB888).copy()
                    pix = QPixmap.fromImage(qimg).scaled(
                        310, 128, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    self.thumb.setPixmap(pix)
                    self.thumb.setText("")
            except Exception:
                pass

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.clicked_callback:
            self.clicked_callback()
        super().mouseReleaseEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for u in event.mimeData().urls():
                if Path(u.toLocalFile()).is_dir():
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        for u in event.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.is_dir():
                self.file_dropped.emit(str(p))
                event.acceptProposedAction()
                return
        event.ignore()


# ----------------------------------------------------------------------
# 后台重建任务：独立进程（取消时可直接结束整棵进程树）
# ----------------------------------------------------------------------
def _jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


class Worker(QObject):
    stage = pyqtSignal(int, str, str)
    progress = pyqtSignal(int, str)
    log = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)
    canceled = pyqtSignal()

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.proc: QProcess | None = None
        self._buf = ""
        self._done_payload = None
        self._failed_payload = None
        self._canceled = False
        self._terminal = False
        self._job_file: Path | None = None
        self._event_path: Path | None = None
        self._event_pos = 0
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(180)
        self._poll_timer.timeout.connect(self._poll_output)

    def _environment(self) -> QProcessEnvironment:
        env = QProcessEnvironment.systemEnvironment()
        parts = [str(ROOT)]
        for base in (ROOT / "vendor", WORKSPACE / "test" / "vendor"):
            if base.is_dir():
                parts.append(str(base))
        try:
            import pycolmap
            parts.append(str(Path(pycolmap.__file__).resolve().parent.parent))
        except Exception:
            pass
        if RECON_SITE.is_dir():
            parts.append(str(RECON_SITE))
        existing = env.value("PYTHONPATH", "")
        if existing:
            parts.extend(existing.split(os.pathsep))
        seen, clean = set(), []
        for p in parts:
            if p and p not in seen:
                seen.add(p)
                clean.append(p)
        env.insert("PYTHONPATH", os.pathsep.join(clean))
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        return env

    def start(self) -> bool:
        job = _jsonable(asdict(self.settings))
        try:
            job_dir = ROOT / ".odmplan_jobs"
            job_dir.mkdir(exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix="job_", suffix=".json", dir=job_dir)
            os.close(fd)
            self._job_file = Path(tmp)
            self._job_file.write_text(json.dumps(job, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
            self._event_path = self._job_file.with_suffix(".events.jsonl")
            self._event_path.write_text("", encoding="utf-8")
        except Exception as exc:
            self.failed.emit(f"无法创建后台任务：{exc}")
            return False

        proc = QProcess(self)
        self.proc = proc
        proc.setProgram(sys.executable)
        proc.setArguments(["-u", str(ROOT / "recon" / "job_runner.py"),
                           str(self._job_file), str(self._event_path)])
        proc.setWorkingDirectory(str(ROOT))
        proc.setProcessEnvironment(self._environment())
        # 事件走文件而不是管道：受限沙箱/部分驱动下 named pipe 不可用
        proc.setStandardInputFile(QProcess.nullDevice())
        proc.setStandardOutputFile(QProcess.nullDevice())
        proc.setStandardErrorFile(QProcess.nullDevice())
        proc.finished.connect(self._finished)
        proc.errorOccurred.connect(self._on_error)
        proc.start()
        if not proc.waitForStarted(5000):
            self._failed_payload = "后台进程启动失败（检查 Python / PYTHONPATH）"
            self._cleanup_job()
            QTimer.singleShot(0, lambda: self.failed.emit(self._failed_payload))
            return False
        self._poll_timer.start()
        return True

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def kill(self):
        self._canceled = True
        if self.proc is None or self.proc.state() == QProcess.NotRunning:
            return
        if os.name == "nt":
            pid = int(self.proc.processId() or 0)
            if pid:
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        timeout=8)
                    return
                except Exception:
                    pass
        self.proc.kill()

    def wait_finished(self, ms: int = 1200) -> bool:
        if self.proc is None:
            return True
        try:
            return self.proc.waitForFinished(ms)
        except Exception:
            return False

    @staticmethod
    def _read_appended(path: Path | None, pos: int):
        if path is None or not path.exists():
            return b"", pos
        try:
            with open(path, "rb") as f:
                f.seek(pos)
                data = f.read()
                return data, f.tell()
        except (OSError, PermissionError):
            return b"", pos

    def _poll_output(self):
        if self.proc is None:
            return
        data, self._event_pos = self._read_appended(self._event_path, self._event_pos)
        if data:
            self._buf += data.decode("utf-8", "replace")
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                self._handle_event_line(line)

    def _handle_event_line(self, line: str):
        line = line.strip()
        if not line or not line.startswith("@@"):
            return
        try:
            msg = json.loads(line[2:])
        except Exception:
            return
        kind = msg.get("type")
        if kind == "stage":
            self.stage.emit(int(msg.get("index", 0)),
                            str(msg.get("title", "")), str(msg.get("sub", "")))
        elif kind == "progress":
            self.progress.emit(int(msg.get("pct", 0)), str(msg.get("message", "")))
        elif kind == "log":
            self.log.emit(str(msg.get("message", "")))
        elif kind == "done":
            self._done_payload = msg
        elif kind == "failed":
            self._failed_payload = str(msg.get("message", "后台进程失败"))

    def _on_error(self, error):
        if error == QProcess.FailedToStart:
            self._failed_payload = "后台进程启动失败（检查 Python / PYTHONPATH）"

    def _finished(self, exit_code: int, _status):
        if self._terminal:
            return
        self._terminal = True
        self._poll_timer.stop()
        try:
            self._poll_output()
        except Exception:
            pass
        self._cleanup_job()
        if self._canceled:
            self.canceled.emit()
            return
        if self._failed_payload:
            self.failed.emit(self._failed_payload)
            return
        if self._done_payload:
            self.done.emit(self._done_payload)
            return
        self.failed.emit(f"后台进程异常退出（code {exit_code}）")

    def _cleanup_job(self):
        self._poll_timer.stop()
        for path in (self._job_file, self._event_path):
            if path is None:
                continue
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
        self._job_file = None
        self._event_path = None


# ----------------------------------------------------------------------
# 主窗口
# ----------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.setWindowIcon(self._make_icon())
        self.resize(1560, 980)
        self.setMinimumSize(1200, 780)

        self.image_dir: Path | None = None
        self.visible_files: list[Path] = []
        self.thermal_files: list[Path] = []
        self.photos: list = []
        self.visible_meta: list[dict] = []
        self._preview_busy = False
        self.output_root = _resolve_output_root(DEFAULT_OUTPUT)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.current_run: Path | None = None
        self.worker: Worker | None = None
        self.gpu_info = probe_gpu()
        self.colmap_info = colmap_info()
        self.openmvs_info = find_openmvs()
        self.colmap_exe = find_colmap()
        self._running = False
        self._closing = False
        self._cancel_started_at = 0.0
        self._initial_tab = -1
        self._last_result = None

        self._build_ui()
        self._apply_theme()
        self._restore_settings()
        self._set_idle_state()

    # ------------------------------------------------------------------
    def _make_icon(self) -> QIcon:
        pm = QPixmap(64, 64)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor("#2f6fed"))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(4, 4, 56, 56, 14, 14)
        p.setPen(QPen(QColor("#ffffff"), 2.2))
        # 立方体 + 俯视栅格，表示“影像 -> 模型 + 正射”
        p.drawRect(18, 22, 28, 22)
        p.drawLine(18, 22, 32, 13)
        p.drawLine(46, 22, 32, 13)
        p.setPen(QPen(QColor("#7ee7ff"), 1.6))
        for y in (29, 36):
            p.drawLine(18, y, 46, y)
        p.drawLine(32, 22, 32, 44)
        p.end()
        return QIcon(pm)

    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        central.setObjectName("root")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(22, 16, 22, 16)
        root.setSpacing(14)
        root.addWidget(self._build_header())
        body = QHBoxLayout()
        body.setSpacing(16)
        side_panel = QWidget()
        side_panel.setFixedWidth(378)
        side_lay = QVBoxLayout(side_panel)
        side_lay.setContentsMargins(0, 0, 0, 0)
        side_lay.setSpacing(10)
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.setFrameShape(QFrame.NoFrame)
        side_scroll.setWidget(self._build_sidebar())
        side_lay.addWidget(side_scroll, 1)
        side_lay.addWidget(self._build_sidebar_footer(), 0)
        body.addWidget(side_panel, 0)
        body.addWidget(self._build_workspace(), 1)
        root.addLayout(body, 1)

    def _build_header(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("header")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(self._make_icon().pixmap(46, 46))
        logo.setFixedSize(46, 46)
        lay.addWidget(logo)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        t = QLabel("ODM<span style='color:#6ee7ff'>plan</span>")
        t.setObjectName("appTitle")
        t.setTextFormat(Qt.RichText)
        s = QLabel("无人机影像三维建模  ·  COLMAP SfM + OpenMVS CUDA + 纹理网格（成功时）+ 正射/DSM")
        s.setObjectName("appSubtitle")
        titles.addWidget(t)
        titles.addWidget(s)
        lay.addLayout(titles)
        lay.addStretch(1)
        self.engine_badge = QLabel("COLMAP · OpenMVS")
        if self.openmvs_info.get("available") and self.colmap_info.get("available"):
            label = "COLMAP SfM · OpenMVS CUDA"
        elif self.openmvs_info.get("available"):
            label = "OpenMVS CUDA · PyCOLMAP SfM"
        elif self.colmap_info.get("available"):
            label = "COLMAP CUDA SfM/MVS"
        else:
            label = "PyCOLMAP · 平面扫描"
        self.engine_badge.setText(label)
        tip_parts = []
        if self.gpu_info.available:
            tip_parts.append(
                f"{self.gpu_info.name}\nCUDA {self.gpu_info.cuda_version} · "
                f"PyTorch {self.gpu_info.torch_version}")
        if self.openmvs_info.get("available"):
            tip_parts.append("稠密/网格：OpenMVS CUDA（失败可回退 COLMAP/平面扫描）")
        elif self.colmap_info.get("available"):
            tip_parts.append("稠密：COLMAP PatchMatch CUDA")
        else:
            tip_parts.append("稠密：平面扫描（CPU/GPU）")
        if self.colmap_info.get("available"):
            tip_parts.append("SfM：CUDA COLMAP GPU SIFT/匹配 + CPU 建图")
        else:
            tip_parts.append("SfM：PyCOLMAP CPU")
        self.engine_badge.setToolTip("\n".join(tip_parts))
        self.engine_badge.setObjectName("badge")
        lay.addWidget(self.engine_badge)
        self.report_btn = QPushButton("质量报告")
        self.report_btn.setObjectName("ghost")
        self.report_btn.setFixedHeight(32)
        self.report_btn.setEnabled(False)
        self.report_btn.clicked.connect(self.open_report)
        lay.addWidget(self.report_btn)
        self.open_btn = QPushButton("打开成果")
        self.open_btn.setObjectName("ghost")
        self.open_btn.setFixedHeight(32)
        self.open_btn.clicked.connect(self.open_output)
        self.open_btn.setEnabled(False)
        lay.addWidget(self.open_btn)
        self.load_result_btn = QPushButton("历史成果")
        self.load_result_btn.setObjectName("ghost")
        self.load_result_btn.setFixedHeight(32)
        self.load_result_btn.clicked.connect(self.load_result_dialog)
        lay.addWidget(self.load_result_btn)
        self.header_status = QLabel("就绪")
        self.header_status.setObjectName("statusOk")
        lay.addWidget(self.header_status)
        return bar

    def _build_sidebar(self) -> QWidget:
        side = QWidget()
        side.setFixedWidth(362)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # 输入
        card = self._card("输入影像", "DATASET")
        self.drop_area = DropArea()
        self.drop_area.clicked_callback = self.choose_source
        self.drop_area.file_dropped.connect(self.load_images)
        card.layout().addWidget(self.drop_area)
        self.choose_btn = QPushButton("选择无人机影像文件夹")
        self.choose_btn.setObjectName("ghost")
        self.choose_btn.clicked.connect(self.choose_source)
        card.layout().addWidget(self.choose_btn)
        lay.addWidget(card)

        # 参数
        card2 = self._card("重建参数", "OPTIONS")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(9)
        grid.addWidget(self._label("质量预设"), 0, 0)
        self.quality_combo = QComboBox()
        self.quality_combo.addItems(["快速预览", "标准", "精细", "沙盒：少图精细"])
        self.quality_combo.setCurrentIndex(1)
        self.quality_combo.setToolTip(
            "沙盒：少图精细 ≈ 1 正射带 + 2～4 倾斜带，每带抽 4～8 张（约 20～40），\n"
            "走精细 OpenMVS。立面糊再加倾斜带，不要先猛加正射张数。")
        self.quality_combo.currentIndexChanged.connect(self._quality_changed)
        grid.addWidget(self.quality_combo, 0, 1)
        grid.addWidget(self._label("模型形态"), 1, 0)
        self.mesh_style_combo = QComboBox()
        self.mesh_style_combo.addItems(["规则化建筑", "真实表面"])
        self.mesh_style_combo.setCurrentIndex(0)
        self.mesh_style_combo.setToolTip(
            "规则化建筑：墙竖直、屋顶拟合平面（LOD2）。\n"
            "宽幅点云有明确的厂房屋面、屋面凸起和独立邻楼时，自动重建这些体量。\n"
            "厂房立面仅建模经多张照片确认的门窗。\n"
            "按建筑和部件从多张照片取色，证据不足时使用标准色。\n"
            "真实表面：OpenMVS/COLMAP 有机网格（原路径）。\n"
            "规则化失败时自动回退真实表面。")
        grid.addWidget(self.mesh_style_combo, 1, 1)
        self.detail_chk = QCheckBox("立面细节（楼层线 / 窗 / 女儿墙）")
        self.detail_chk.setChecked(True)
        self.detail_chk.setToolTip(
            "普通建筑按层高生成立面细节，挑檐和女儿墙由主网格生成。\n"
            "厂房仅为已确认的窗添加窗框和窗台。关闭后仍保留已确认的门窗。")
        grid.addWidget(self.detail_chk, 3, 0, 1, 2)
        self.win_source_combo = QComboBox()
        self.win_source_combo.addItems(["示意窗格（规则等距）", "照片检窗（实验）"])
        self.win_source_combo.setToolTip(
            "示意窗格：按层高/开间生成等距窗，稳定、不依赖外部模型。\n"
            "照片检窗：先把每面墙整流成正立面图，用 win_det_heatmaps 的\n"
            "ResNet18 权重找窗四角，再映回墙面。需要单独的三方推理环境；\n"
            "环境缺失、无 CUDA 或一个窗都没检出时自动回退示意窗格。")
        grid.addWidget(self.win_source_combo, 4, 0, 1, 2)
        self.door_source_combo = QComboBox()
        self.door_source_combo.addItems(["示意门", "照片检门（高置信正门）"])
        self.door_source_combo.setCurrentIndex(1)   # 默认照片检门（一键即走照片门）
        self.door_source_combo.setToolTip(
            "示意门：只摆规则门，稳定、不依赖外部模型；没有检测结果的楼仍在入口边放一扇。\n"
            "照片检门：每面墙整流成正立面图，用 ArchiVision(YOLOv8-seg) 与\n"
            "Grounding DINO 各检一遍。同一栋楼可以在多条外墙上有门：\n"
            "· 两种方法都框住、完整竖框、贴地、分数都够高的正门 → 照片门\n"
            "· 两法共识但分数偏低/被遮挡扩展，或单方法但扩展过的开口 → 按候选位置摆示意门\n"
            "· 检不到或判定不是门的立面不摆门，不编造\n"
            "环境缺失、无 CUDA 或没有任何结果时，整栋回退到入口边示意门。")
        grid.addWidget(self.door_source_combo, 5, 0, 1, 2)
        grid.addWidget(self._label("最多影像"), 2, 0)
        self.image_spin = QSpinBox()
        self.image_spin.setRange(6, 500)
        self.image_spin.setSingleStep(4)
        self.image_spin.setValue(80)
        self.image_spin.setSuffix(" 张")
        self.image_spin.valueChanged.connect(self._on_image_spin_changed)
        grid.addWidget(self.image_spin, 2, 1)
        card2.layout().addLayout(grid)

        # 高级参数默认折叠，避免侧栏过长
        self.adv_btn = QToolButton()
        self.adv_btn.setObjectName("logToggle")
        self.adv_btn.setText("高级参数 ▸")
        self.adv_btn.setCheckable(True)
        self.adv_btn.setFixedHeight(26)
        self.adv_btn.toggled.connect(self._toggle_advanced)
        card2.layout().addWidget(self.adv_btn)
        self.adv_panel = QWidget()
        adv = QGridLayout(self.adv_panel)
        adv.setContentsMargins(0, 2, 0, 0)
        adv.setHorizontalSpacing(10)
        adv.setVerticalSpacing(9)
        adv.addWidget(self._label("mesh-size"), 0, 0)
        self.mesh_size_spin = QSpinBox()
        self.mesh_size_spin.setRange(50_000, 4_000_000)
        self.mesh_size_spin.setSingleStep(50_000)
        self.mesh_size_spin.setValue(500_000)
        self.mesh_size_spin.setGroupSeparatorShown(True)
        self.mesh_size_spin.setToolTip(
            "网格目标三角面数上限（OpenMVS decimate / Poisson 简化）。")
        adv.addWidget(self.mesh_size_spin, 0, 1)
        adv.addWidget(self._label("正射分辨率"), 1, 0)
        self.ortho_spin = QDoubleSpinBox()
        self.ortho_spin.setRange(1.0, 50.0)
        self.ortho_spin.setDecimals(1)
        self.ortho_spin.setValue(5.0)
        self.ortho_spin.setSuffix(" cm/px")
        self.ortho_spin.setToolTip(
            "正射目标分辨率；实际会按点云平均点距自动限制，\n"
            "避免把单点噪声放大成彩椒状影像。报告与 bounds.json 记录 requested/actual。")
        adv.addWidget(self.ortho_spin, 1, 1)
        adv.addWidget(self._label("DSM 分辨率"), 2, 0)
        self.dem_spin = QDoubleSpinBox()
        self.dem_spin.setRange(1.0, 100.0)
        self.dem_spin.setDecimals(1)
        self.dem_spin.setValue(10.0)
        self.dem_spin.setSuffix(" cm/px")
        self.dem_spin.setToolTip(
            "DSM 目标分辨率；实际会按点距自动限制，并做中值/高斯平滑。")
        adv.addWidget(self.dem_spin, 2, 1)
        self.night_deblur_check = QCheckBox("夜间影像增强（去噪 + CLAHE + 锐化）")
        self.night_deblur_check.setChecked(False)
        self.night_deblur_check.setToolTip(
            "生成去噪 / CLAHE / 反锐化影像（可缩工作长边加速）；\n"
            "不是 PSF 反卷积去模糊。副本保留 EXIF GPS/焦距，供 SfM 使用。")
        adv.addWidget(self.night_deblur_check, 3, 0, 1, 2)
        self.night_mask_check = QCheckBox("夜间自动 mask（过曝灯光 / 暗天空）")
        self.night_mask_check.setChecked(False)
        self.night_mask_check.setToolTip(
            "自动屏蔽过曝灯光、顶部暗天空与边界，供 COLMAP/OpenMVS 使用；\n"
            "可与影像增强分开开关，便于排查暗立面被抠过多的问题。")
        adv.addWidget(self.night_mask_check, 4, 0, 1, 2)
        self.prior_check = QCheckBox("强制使用 RTK/GPS 位置先验（BA）")
        self.prior_check.setChecked(False)
        self.prior_check.setToolTip(
            "把 EXIF/XMP 位置转成局部 ENU，作为 COLMAP 位置 prior 参与 BA，\n"
            "并强制 GPS 邻域匹配；不强制姿态先验。\n"
            "与增强 / mask 独立，不会因勾选夜间而自动打开。")
        adv.addWidget(self.prior_check, 5, 0, 1, 2)
        self.adv_panel.setVisible(False)
        card2.layout().addWidget(self.adv_panel)
        self.param_hint = QLabel("按航段分层抽样；本次参数写入 options.json。")
        self.param_hint.setObjectName("hint")
        self.param_hint.setWordWrap(True)
        card2.layout().addWidget(self.param_hint)
        self.gpu_check = QCheckBox()
        if self.gpu_info.available:
            self.gpu_check.setText(f"平面扫描回退使用 GPU（{self.gpu_info.short_name}）")
            self.gpu_check.setChecked(True)
            self.gpu_check.setToolTip(
                f"CUDA {self.gpu_info.cuda_version} · {self.gpu_info.total_memory_gb} GB\n"
                "仅影响平面扫描稠密回退路径；OpenMVS / COLMAP PatchMatch 不依赖此勾选。")
        else:
            self.gpu_check.setText("平面扫描 GPU 不可用（CPU）")
            self.gpu_check.setChecked(False)
            self.gpu_check.setEnabled(False)
            self.gpu_check.setToolTip(self.gpu_info.reason or "未检测到 CUDA")
        card2.layout().addWidget(self.gpu_check)
        self.cuda_sfm_check = QCheckBox()
        if self.colmap_info.get("available") and self.openmvs_info.get("available"):
            self.cuda_sfm_check.setText("启用 GPU 引擎（CUDA SfM + OpenMVS）")
            self.cuda_sfm_check.setChecked(True)
            self.cuda_sfm_check.setToolTip(
                f"COLMAP：{self.colmap_info.get('version', 'COLMAP')}\n"
                f"OpenMVS：{self.openmvs_info.get('dir', '')}\n"
                "勾选：CUDA COLMAP SfM + OpenMVS CUDA 稠密/网格。\n"
                "取消：CPU SfM + 平面扫描稠密。")
        elif self.colmap_info.get("available"):
            self.cuda_sfm_check.setText("启用 GPU 引擎（CUDA COLMAP SfM/MVS）")
            self.cuda_sfm_check.setChecked(True)
            self.cuda_sfm_check.setToolTip(
                f"{self.colmap_info.get('version', 'COLMAP')}\n"
                f"{self.colmap_info.get('path', '')}\n"
                "勾选：CUDA COLMAP SfM + PatchMatch 稠密。\n"
                "取消：CPU SfM + 平面扫描。")
        elif self.openmvs_info.get("available"):
            self.cuda_sfm_check.setText("启用 OpenMVS CUDA（SfM 仍为 CPU）")
            self.cuda_sfm_check.setChecked(True)
            self.cuda_sfm_check.setToolTip(
                f"OpenMVS：{self.openmvs_info.get('dir', '')}\n"
                "勾选：PyCOLMAP CPU SfM + OpenMVS CUDA 稠密。\n"
                "取消：CPU SfM + 平面扫描。")
        else:
            self.cuda_sfm_check.setText("GPU 引擎未安装（CPU SfM / 平面扫描）")
            self.cuda_sfm_check.setChecked(False)
            self.cuda_sfm_check.setEnabled(False)
            self.cuda_sfm_check.setToolTip(
                str(self.colmap_info.get("reason", "")) + " " +
                str(self.openmvs_info.get("reason", "未找到 OpenMVS CUDA")))
        card2.layout().addWidget(self.cuda_sfm_check)
        self.b3dm_check = QCheckBox("导出单瓦片 3D Tiles（tileset + b3dm）")
        self.b3dm_check.setChecked(True)
        self.b3dm_check.setToolTip(
            "导出单块 tileset.json + model.b3dm（无多级 LOD 瓦片树）；CesiumJS 可加载。")
        card2.layout().addWidget(self.b3dm_check)
        outrow = QHBoxLayout()
        outrow.addWidget(self._label("输出"))
        self.out_edit = QLineEdit(str(self.output_root))
        self.out_edit.setReadOnly(True)
        self.out_edit.setCursorPosition(0)
        self.out_edit.setToolTip(str(self.output_root))
        outrow.addWidget(self.out_edit, 1)
        self.out_browse = QPushButton("…")
        self.out_browse.setObjectName("mini")
        self.out_browse.setFixedWidth(36)
        self.out_browse.clicked.connect(self.choose_output)
        outrow.addWidget(self.out_browse)
        card2.layout().addLayout(outrow)
        lay.addWidget(card2)
        lay.addStretch(1)
        return side

    @staticmethod
    def _label(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("fieldLabel")
        return lab

    def _build_sidebar_footer(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)
        self.start_btn = QPushButton("开始影像建模")
        self.start_btn.setObjectName("primary")
        self.start_btn.setMinimumHeight(46)
        self.start_btn.clicked.connect(self.start_reconstruction)
        lay.addWidget(self.start_btn)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setMinimumHeight(36)
        self.cancel_btn.clicked.connect(self.cancel_reconstruction)
        self.cancel_btn.hide()
        lay.addWidget(self.cancel_btn)
        note = QLabel("只使用 `_V` 可见光；`_T` 热红外自动忽略。")
        note.setObjectName("footnote")
        note.setWordWrap(True)
        lay.addWidget(note)
        return w

    def _card(self, title: str, eyebrow: str) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 11, 14, 12)
        lay.setSpacing(7)
        head = QHBoxLayout()
        head.setSpacing(8)
        e = QLabel(eyebrow)
        e.setObjectName("eyebrow")
        t = QLabel(title)
        t.setObjectName("cardTitle")
        head.addWidget(e)
        head.addWidget(t)
        head.addStretch(1)
        lay.addLayout(head)
        return card

    def _build_workspace(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.tab_model = QPushButton("三维模型")
        self.tab_raster = QPushButton("正射与 DSM")
        self.tab_images = QPushButton("影像总览")
        for b in (self.tab_model, self.tab_raster, self.tab_images):
            b.setObjectName("tabBtn")
            b.setCheckable(True)
            b.setMinimumHeight(34)
            b.clicked.connect(self._tab_clicked)
        self.tab_model.setFixedWidth(100)
        self.tab_raster.setFixedWidth(112)
        self.tab_images.setFixedWidth(100)
        self.tab_model.setChecked(True)
        tabs_lay = QHBoxLayout()
        tabs_lay.setContentsMargins(0, 0, 0, 0)
        tabs_lay.setSpacing(8)
        for b in (self.tab_model, self.tab_raster, self.tab_images):
            tabs_lay.addWidget(b)
        tabs_lay.addStretch(1)
        top.addLayout(tabs_lay, 0)
        top.addSpacing(10)
        self.model_bar = QWidget()
        bar = QHBoxLayout(self.model_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(7)
        self.view_combo = QComboBox()
        self.view_combo.addItems(["等轴视角", "正面", "侧面", "顶视"])
        self.view_combo.setFixedWidth(94)
        self.view_combo.currentIndexChanged.connect(
            lambda i: self.viewer.set_view(["iso", "front", "side", "top"][max(0, min(3, i))]))
        bar.addWidget(self.view_combo)
        self.color_combo = QComboBox()
        self.color_combo.addItems(["真实颜色", "高程着色"])
        self.color_combo.setFixedWidth(100)
        self.color_combo.currentIndexChanged.connect(lambda i: self.viewer.set_color_mode(i))
        bar.addWidget(self.color_combo)
        self.points_chk = QCheckBox("点云")
        self.points_chk.setChecked(True)
        self.points_chk.toggled.connect(lambda v: self.viewer.set_show_points(v))
        bar.addWidget(self.points_chk)
        self.mesh_vis_chk = QCheckBox("网格")
        self.mesh_vis_chk.setChecked(False)
        self.mesh_vis_chk.toggled.connect(lambda v: self.viewer.set_show_mesh(v))
        self.mesh_vis_chk.setEnabled(False)
        bar.addWidget(self.mesh_vis_chk)
        self.wire_chk = QCheckBox("线框")
        self.wire_chk.toggled.connect(lambda v: self.viewer.set_wireframe(v))
        self.wire_chk.setEnabled(False)
        bar.addWidget(self.wire_chk)
        self.texture_chk = QCheckBox("纹理")
        self.texture_chk.setChecked(True)
        self.texture_chk.setToolTip(
            "显示已有的照片正射/图集纹理。\n"
            "规则化建筑使用分组材质，照片取色无需打开纹理。\n"
            "仅当成果里已有图集时才能勾选。")
        self.texture_chk.setEnabled(False)
        self.texture_chk.toggled.connect(lambda v: self.viewer.set_show_texture(v))
        bar.addWidget(self.texture_chk)
        self.traj_chk = QCheckBox("相机轨迹")
        self.traj_chk.toggled.connect(lambda v: self.viewer.set_show_trajectory(v))
        bar.addWidget(self.traj_chk)
        self.auto_chk = QCheckBox("自动旋转")
        self.auto_chk.toggled.connect(lambda v: self.viewer.set_auto_rotate(v))
        bar.addWidget(self.auto_chk)
        bar.addStretch(1)
        top.addWidget(self.model_bar, 1)

        self.raster_bar = QWidget()
        rbar = QHBoxLayout(self.raster_bar)
        rbar.setContentsMargins(0, 0, 0, 0)
        rbar.setSpacing(7)
        self.raster_combo = QComboBox()
        self.raster_combo.addItems(["正射影像 odm_orthophoto.tif", "DSM 晕渲 dsm.tif"])
        self.raster_combo.setFixedWidth(250)
        self.raster_combo.currentIndexChanged.connect(self._raster_changed)
        rbar.addWidget(self.raster_combo)
        rbar.addStretch(1)
        self.raster_info = QLabel("ODM 风格栅格成果")
        self.raster_info.setObjectName("hint")
        rbar.addWidget(self.raster_info)
        self.raster_bar.setVisible(False)
        top.addWidget(self.raster_bar, 1)
        lay.addLayout(top)

        # 中央：模型 / 栅格 / 影像
        self.center_stack = QStackedWidget()
        self.model_stack = QStackedWidget()
        placeholder = QFrame()
        placeholder.setObjectName("viewport")
        ph = QVBoxLayout(placeholder)
        ph.setContentsMargins(40, 40, 40, 40)
        ph.addStretch(1)
        icon = QLabel("◈")
        icon.setObjectName("bigIcon")
        icon.setAlignment(Qt.AlignCenter)
        ph.addWidget(icon)
        self.placeholder_title = QLabel("等待无人机影像文件夹")
        self.placeholder_title.setObjectName("placeholderTitle")
        self.placeholder_title.setAlignment(Qt.AlignCenter)
        ph.addWidget(self.placeholder_title)
        self.placeholder_sub = QLabel(
            "选择 DJI 影像文件夹后，系统会读取 XMP 中的 RTK 位置、云台姿态与焦距，\n"
            "自动完成空三、稠密点云、网格，并输出 ODM 风格的正射影像与 DSM")
        self.placeholder_sub.setObjectName("placeholderSub")
        self.placeholder_sub.setAlignment(Qt.AlignCenter)
        ph.addWidget(self.placeholder_sub)
        ph.addSpacing(18)
        steps = QLabel("① 数据集      ② 影像筛选      ③ SfM 空三      ④ 稠密 MVS\n"
                       "⑤ 网格      ⑥ 正射/DSM      ⑦ 报告")
        steps.setObjectName("placeholderSteps")
        steps.setAlignment(Qt.AlignCenter)
        ph.addWidget(steps)
        ph.addStretch(1)
        self.model_stack.addWidget(placeholder)
        self.viewport = QFrame()
        self.viewport.setObjectName("viewport")
        vl = QVBoxLayout(self.viewport)
        vl.setContentsMargins(1, 1, 1, 1)
        self.viewer = GLViewer()
        vl.addWidget(self.viewer)
        self.model_stack.addWidget(self.viewport)
        self.center_stack.addWidget(self.model_stack)

        raster_page = QFrame()
        raster_page.setObjectName("viewport")
        rl = QVBoxLayout(raster_page)
        rl.setContentsMargins(12, 12, 12, 12)
        self.raster_title = QLabel("正射影像 / DSM")
        self.raster_title.setObjectName("panelTitle")
        rl.addWidget(self.raster_title)
        rscroll = QScrollArea()
        rscroll.setWidgetResizable(True)
        rscroll.setFrameShape(QFrame.NoFrame)
        self.raster_label = ScaledImageLabel(placeholder="运行重建后显示正射影像与 DSM")
        rscroll.setWidget(self.raster_label)
        rl.addWidget(rscroll, 1)
        self.center_stack.addWidget(raster_page)

        images_page = QFrame()
        images_page.setObjectName("viewport")
        il = QVBoxLayout(images_page)
        il.setContentsMargins(12, 12, 12, 12)
        self.key_title = QLabel("影像总览")
        self.key_title.setObjectName("panelTitle")
        il.addWidget(self.key_title)
        iscroll = QScrollArea()
        iscroll.setWidgetResizable(True)
        iscroll.setFrameShape(QFrame.NoFrame)
        self.key_label = ScaledImageLabel(placeholder="载入影像文件夹后显示联系表")
        iscroll.setWidget(self.key_label)
        il.addWidget(iscroll, 1)
        self.center_stack.addWidget(images_page)
        lay.addWidget(self.center_stack, 1)

        # 指标条
        self.stats_bar = QWidget()
        st = QHBoxLayout(self.stats_bar)
        st.setContentsMargins(2, 0, 2, 0)
        st.setSpacing(8)
        self.stat_labels = {}
        for key, text in [("points", "点云 —"), ("faces", "网格 —"),
                          ("texture", "纹理 —"),
                          ("ortho", "正射 —"), ("dsm", "DSM —"),
                          ("time", "耗时 —"), ("scale", "尺度 相对")]:
            lab = QLabel(text)
            lab.setObjectName("pill")
            st.addWidget(lab)
            self.stat_labels[key] = lab
        st.addStretch(1)
        hint = QLabel("左键旋转 · 右键平移 · 滚轮缩放 · 双击复位 · 1/2/3/4 切换视角")
        hint.setObjectName("hint")
        st.addWidget(hint)
        lay.addWidget(self.stats_bar)

        # 底部：阶段 + 进度 + 日志
        bottom = QFrame()
        bottom.setObjectName("card")
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(14, 11, 14, 12)
        bl.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(7)
        self.stage_chips = []
        for i, name in enumerate(STAGE_TITLES):
            chip = StageChip(i, name)
            self.stage_chips.append(chip)
            row.addWidget(chip)
        bl.addLayout(row)
        progress_row = QHBoxLayout()
        progress_row.setSpacing(12)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        progress_row.addWidget(self.progress, 1)
        self.progress_text = QLabel("0%")
        self.progress_text.setObjectName("progressPct")
        self.progress_text.setFixedWidth(42)
        self.progress_text.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        progress_row.addWidget(self.progress_text)
        self.log_btn = QToolButton()
        self.log_btn.setText("日志 ▾")
        self.log_btn.setObjectName("logToggle")
        self.log_btn.clicked.connect(self.toggle_log)
        progress_row.addWidget(self.log_btn)
        bl.addLayout(progress_row)
        self.status_msg = QLabel("就绪：选择影像文件夹，然后开始建模")
        self.status_msg.setObjectName("statusMsg")
        bl.addWidget(self.status_msg)
        self.log_edit = QPlainTextEdit()
        self.log_edit.setObjectName("log")
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumBlockCount(4000)
        self.log_edit.setFixedHeight(150)
        self.log_edit.setVisible(False)
        bl.addWidget(self.log_edit)
        lay.addWidget(bottom)
        return w

    # ------------------------------------------------------------------
    def _apply_theme(self):
        self.setStyleSheet("""
        * { font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; }
        QMainWindow, QWidget#root { background: #090c12; }
        QFrame#header { background: transparent; }
        QLabel#appTitle { color: #f3f6fc; font-size: 27px; font-weight: 800; letter-spacing: 1px; }
        QLabel#appSubtitle { color: #78849a; font-size: 11px; letter-spacing: .3px; }
        QLabel#badge { color: #96a7c2; background: #111722; border: 1px solid #202b3a;
                       border-radius: 11px; padding: 5px 11px; font-size: 10px; }
        QLabel#statusOk { color: #6ee7b7; background: #0f1d1b; border: 1px solid #1f3b35;
                          border-radius: 11px; padding: 5px 12px; font-size: 10px; }
        QFrame#card { background: #10151f; border: 1px solid #1d2634; border-radius: 12px; }
        QLabel#eyebrow { color: #5b8cff; font-size: 9px; font-weight: 800; letter-spacing: 1.5px; }
        QLabel#cardTitle { color: #e8eef9; font-size: 13px; font-weight: 650; }
        QLabel#fieldLabel { color: #8793a8; font-size: 11px; }
        QLabel#hint, QLabel#footnote { color: #657187; font-size: 10px; line-height: 1.5; }
        QLabel#fileName { color: #e9eff9; font-size: 12px; font-weight: 600; }
        QLabel#fileMeta { color: #768298; font-size: 10px; }
        QFrame#dropArea { background: #0c111a; border: 1px dashed #2a3548; border-radius: 10px; }
        QFrame#dropArea:hover { border-color: #4d6da0; background: #0e1420; }
        QPushButton { color: #d5deed; background: #151c28; border: 1px solid #263246;
                      border-radius: 8px; padding: 7px 12px; font-size: 11px; }
        QPushButton:hover { background: #1a2433; border-color: #3b5475; }
        QPushButton:pressed { background: #111824; }
        QPushButton:disabled { color: #5c6678; background: #111620; border-color: #1e2634; }
        QPushButton#primary { color: #ffffff; border: none; border-radius: 9px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4f7df5, stop:0.55 #548ef4, stop:1 #34c4df);
            font-size: 14px; font-weight: 700; letter-spacing: .5px; }
        QPushButton#primary:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 #628cf8, stop:1 #49d5ec); }
        QPushButton#primary:disabled { background: #1b2230; color: #667086; }
        QPushButton#danger { color: #ffb4b4; border-color: #53313a; background: #1c1318; }
        QPushButton#ghost { background: #111823; }
        QPushButton#mini { padding: 5px; min-width: 24px; }
        QPushButton#tabBtn { background: transparent; border: 1px solid transparent;
                             color: #8793a8; font-size: 12px; font-weight: 600; }
        QPushButton#tabBtn:hover { color: #d7e2f5; }
        QPushButton#tabBtn:checked { background: #17202f; color: #eaf2ff; border-color: #2a3d5c; }
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { color: #e2e9f5; background: #0b1018;
            border: 1px solid #243044; border-radius: 7px; padding: 5px 8px; min-height: 22px; font-size: 11px; }
        QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #37506f; }
        QComboBox QAbstractItemView { background: #121925; color: #dce5f4; border: 1px solid #29364a;
                                      selection-background-color: #23364f; outline: none; }
        QComboBox::drop-down { border: none; width: 20px; }
        QSpinBox::up-button, QSpinBox::down-button,
        QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 16px; background: #111722; border: none; }
        QCheckBox { color: #aab6c9; font-size: 11px; spacing: 7px; }
        QCheckBox::indicator { width: 15px; height: 15px; border-radius: 4px;
                               border: 1px solid #364359; background: #0b1018; }
        QCheckBox::indicator:checked { background: #4f7df5; border-color: #4f7df5; }
        QFrame#viewport { background: #070a10; border: 1px solid #1b2432; border-radius: 11px; }
        QLabel#bigIcon { color: #3e5b8c; font-size: 64px; }
        QLabel#placeholderTitle { color: #dbe6f8; font-size: 20px; font-weight: 650; }
        QLabel#placeholderSub { color: #78859c; font-size: 12px; line-height: 1.6; }
        QLabel#placeholderSteps { color: #4f6688; font-size: 10px; letter-spacing: 1px; }
        QLabel#pill { color: #9facbf; background: #101722; border: 1px solid #202b3b;
                      border-radius: 10px; padding: 4px 9px; font-size: 10px; }
        QLabel#panelTitle { color: #dbe5f5; font-size: 13px; font-weight: 600; padding: 2px 4px; }
        QLabel#progressPct { color: #6ee7ff; font-family: "Cascadia Mono", Consolas; font-size: 11px; }
        QLabel#statusMsg { color: #93a0b5; font-size: 11px; }
        QFrame#stageChip { background: #0c111a; border: 1px solid #1b2432; border-radius: 8px; }
        QFrame#stageChip[state="active"] { background: #101c31; border-color: #4f7df5; }
        QFrame#stageChip[state="done"] { background: #0e1b1c; border-color: #1f4a45; }
        QFrame#stageChip[state="error"] { background: #1c1115; border-color: #5a2b35; }
        QFrame#stageChip[state="skipped"] { background: #0e1219; border-color: #202938; }
        QLabel#stageTitle { color: #cbd6e8; font-size: 10px; font-weight: 600; }
        QLabel#stageSub { color: #66738a; font-size: 9px; }
        QLabel#stageNum { color: #8796ad; background: #141c29; border-radius: 12px; font-size: 10px; }
        QFrame#stageChip[state="active"] QLabel#stageNum { color: #fff; background: #4f7df5; }
        QFrame#stageChip[state="done"] QLabel#stageNum { color: #6ee7b7; background: #17332f; }
        QFrame#stageChip[state="error"] QLabel#stageNum { color: #ff9d9d; background: #3a1e25; }
        QProgressBar { background: #0b1018; border: none; border-radius: 3px; }
        QProgressBar::chunk { border-radius: 3px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4f7df5, stop:1 #4de3f2); }
        QToolButton#logToggle { color: #8795ab; background: #111823; border: 1px solid #243044;
                                border-radius: 6px; padding: 3px 8px; font-size: 10px; }
        QPlainTextEdit#log { color: #9fb0c9; background: #080c12; border: 1px solid #1c2534;
                             border-radius: 7px; padding: 7px;
                             font-family: "Cascadia Mono", Consolas, monospace; font-size: 10px; }
        QScrollArea { background: transparent; border: none; }
        QScrollBar:vertical { background: #0b1018; width: 9px; border: none; }
        QScrollBar::handle:vertical { background: #273248; border-radius: 4px; min-height: 24px; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        QScrollBar::handle:horizontal { background: #273248; border-radius: 4px; min-width: 24px; }
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
        QToolTip { color: #d8e3f4; background: #121a27; border: 1px solid #2d3c52; padding: 4px; }
        """)

    # ------------------------------------------------------------------
    def _restore_settings(self):
        s = QSettings(APP_NAME, APP_NAME)
        geo = s.value("geometry")
        if geo:
            self.restoreGeometry(geo)
        out = s.value("output_root")
        self.output_root = _resolve_output_root(out, prefer_project_default=True)
        self.output_root.mkdir(parents=True, exist_ok=True)
        if hasattr(self, "out_edit"):
            self.out_edit.setText(str(self.output_root))
            self.out_edit.setToolTip(str(self.output_root))
        last = s.value("last_source", "")
        if last and Path(last).is_dir():
            self.image_dir = Path(last)
        else:
            self.image_dir = default_image_dir()
        ms = str(s.value("mesh_style", "lod2") or "lod2")
        if hasattr(self, "mesh_style_combo"):
            self.mesh_style_combo.setCurrentIndex(0 if ms == "lod2" else 1)
        if hasattr(self, "detail_chk"):
            # QSettings 无记录时默认开启立面细节
            raw = s.value("lod_detail")
            if raw is None:
                self.detail_chk.setChecked(True)
            else:
                detail = str(raw).strip().lower()
                self.detail_chk.setChecked(detail not in ("false", "0", "no", "off"))
        if hasattr(self, "win_source_combo"):
            # 默认保持示意窗；照片检窗要用户显式切过去
            wsrc = str(s.value("lod_window_source", "demo") or "demo").strip().lower()
            self.win_source_combo.setCurrentIndex(1 if wsrc == "photo" else 0)
        if hasattr(self, "door_source_combo"):
            # 门源默认照片检门；老版本存过 demo 的做一次性迁移（之后仍按用户选择）
            dsrc = str(s.value("lod_door_source", "") or "").strip().lower()
            migrated = str(s.value("lod_door_source_migrated", "") or "").strip()
            if not migrated:
                dsrc = "photo"
                s.setValue("lod_door_source", "photo")
                s.setValue("lod_door_source_migrated", "1")
            elif not dsrc:
                dsrc = "photo"
            self.door_source_combo.setCurrentIndex(1 if dsrc == "photo" else 0)
        if self.image_dir and self.image_dir.is_dir():
            QTimer.singleShot(120, lambda: self.load_images(self.image_dir, silent=True))

    def closeEvent(self, event):
        if self._running:
            if not self._cancel_started_at:
                if QMessageBox.question(self, "正在重建",
                                        "重建仍在进行，确定取消并退出吗？",
                                        QMessageBox.Yes | QMessageBox.No,
                                        QMessageBox.No) != QMessageBox.Yes:
                    event.ignore()
                    return
            self._closing = True
            self._running = False
            if self.worker is not None:
                self.worker.kill()
                self.worker.wait_finished(1200)
            self._save_window_settings()
            event.accept()
            return
        if self.worker is not None:
            self.worker.kill()
            self.worker.wait_finished(600)
        self._save_window_settings()
        event.accept()

    def _save_window_settings(self):
        s = QSettings(APP_NAME, APP_NAME)
        s.setValue("geometry", self.saveGeometry())
        s.setValue("last_source", str(self.image_dir) if self.image_dir else "")
        s.setValue("output_root", str(_resolve_output_root(self.output_root)))
        if hasattr(self, "mesh_style_combo"):
            s.setValue("mesh_style",
                       "lod2" if self.mesh_style_combo.currentIndex() == 0 else "organic")
        if hasattr(self, "detail_chk"):
            s.setValue("lod_detail", bool(self.detail_chk.isChecked()))
        if hasattr(self, "win_source_combo"):
            s.setValue("lod_window_source",
                       "photo" if self.win_source_combo.currentIndex() == 1 else "demo")
        if hasattr(self, "door_source_combo"):
            s.setValue("lod_door_source",
                       "photo" if self.door_source_combo.currentIndex() == 1 else "demo")

    # ------------------------------------------------------------------
    def load_images(self, folder: str | Path, silent: bool = False):
        folder = Path(folder)
        if not folder.is_dir():
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            dataset = odm_project.scan_dataset(folder)
            if len(dataset.visible) < 5:
                raise RuntimeError(f"仅找到 {len(dataset.visible)} 张可见光影像，至少需要 3 张。")
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            if not silent:
                QMessageBox.critical(self, "无法读取影像文件夹", str(exc))
            return
        QApplication.restoreOverrideCursor()

        self.image_dir = folder
        self.visible_files = dataset.visible
        self.thermal_files = dataset.thermal
        self.photos = dataset.photos
        by_name = {p.filename: p for p in dataset.photos}
        self.visible_meta = [
            by_name[p.name].to_legacy_dict() for p in dataset.visible
            if p.name in by_name]
        n = len(dataset.visible)
        rtk = dataset.rtk_count
        width, height = dataset.width, dataset.height
        first = dataset.visible[0]
        self.drop_area.set_folder(folder, n, dataset.summary(), first)
        self.placeholder_title.setText("无人机影像已就绪")
        self.placeholder_sub.setText(
            f"{n} 张可见光 · 热红外 {len(dataset.thermal)} 张（忽略）· RTK {rtk} 张 · {width}×{height}\n"
            "点击「开始影像建模」执行 SfM、稠密 MVS、网格，并输出正射影像与 DSM")
        self.status_msg.setText(f"已载入 {n} 张可见光影像：{folder.name}")
        self.header_status.setText("影像就绪")
        self._preview_busy = True
        self.image_spin.setValue(min(int(self.image_spin.value()) or 80, n))
        self._preview_busy = False
        self.start_btn.setEnabled(True)
        if not silent:
            self._append_log(f"选择影像文件夹：{folder}")
            self._append_log(dataset.summary())
        self._refresh_selection_preview()
        if self._initial_tab >= 0:
            self._tab_index(self._initial_tab)
        else:
            self.tab_images.setChecked(False)
            self.tab_model.setChecked(True)
            self.center_stack.setCurrentIndex(0)
            self.model_bar.setVisible(True)
            self.raster_bar.setVisible(False)

    def choose_source(self):
        start = str(self.image_dir if self.image_dir else (WORKSPACE / "三维建模"))
        d = QFileDialog.getExistingDirectory(self, "选择无人机影像文件夹", start)
        if d:
            self.load_images(d)

    def choose_output(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出目录", str(self.output_root))
        if d:
            self.output_root = _resolve_output_root(d)
            self.output_root.mkdir(parents=True, exist_ok=True)
            self.out_edit.setText(str(self.output_root))
            self.out_edit.setCursorPosition(0)
            self.out_edit.setToolTip(str(self.output_root))
            self._append_log(f"输出目录：{self.output_root}")

    # ------------------------------------------------------------------
    def _quality_key(self) -> str:
        keys = ["fast", "standard", "high", "sandbox"]
        idx = self.quality_combo.currentIndex()
        return keys[idx] if 0 <= idx < len(keys) else "standard"

    def _quality_changed(self, idx: int):
        settings = Settings(image_dir=self.image_dir or Path("."),
                            output_root=self.output_root)
        key = self._quality_key()
        settings.apply_quality(key)
        self._preview_busy = True
        self.image_spin.setValue(settings.max_images)
        self._preview_busy = False
        if key == "sandbox":
            # 沙盒默认关先验，避免 GPS 冲突拧空三；用户仍可手动勾选
            self.prior_check.setChecked(bool(settings.force_prior_position))
        self.mesh_size_spin.setValue(settings.max_mesh_faces)
        self.ortho_spin.setValue(settings.ortho_resolution_cm)
        self.dem_spin.setValue(settings.dem_resolution_cm)
        self._refresh_selection_preview()

    def _on_image_spin_changed(self, _value: int = 0):
        if self._preview_busy:
            return
        self._refresh_selection_preview()

    def _refresh_selection_preview(self):
        """建模前 dry-run 选片：更新提示与沙盒联系表。"""
        if not self.visible_files:
            return
        from recon import dji
        key = self._quality_key()
        mode = "sandbox" if key == "sandbox" else "default"
        max_n = int(self.image_spin.value())
        try:
            selected, meta = dji.select_images(
                self.visible_files, self.visible_meta,
                max_images=max_n, mode=mode)
            info = dji.selection_summary(meta)
        except Exception as exc:
            self.param_hint.setText(f"选片预览失败：{exc}")
            return
        n_all = len(self.visible_files)
        yaw = info.get("yaw_coverage") or {}
        weak = list(yaw.get("weak") or [])
        weak_txt = (
            f" 弱方位：{'、'.join(weak)} — 立面糊时优先补这些倾斜带。"
            if weak else "")
        if key == "sandbox":
            self.param_hint.setText(
                f"将选用：正射 {info['nadir']} · 倾斜 {info['oblique']} · "
                f"共 {info['total']} / 上限 {max_n}（可见光 {n_all}）。"
                f"{weak_txt or '立面糊再加倾斜带，勿猛加正射张数。'}")
            self.key_title.setText(
                f"拟选用 · 正射 {info['nadir']} · 倾斜 {info['oblique']} · "
                f"{info['total']} 张"
                + (f" · 弱:{'、'.join(weak[:4])}" if weak else ""))
            try:
                CACHE_DIR.mkdir(exist_ok=True)
                preview = CACHE_DIR / (
                    f"contact_sel_{abs(hash(str(self.image_dir))) % 10**8}_"
                    f"{mode}_{max_n}_{info['total']}.jpg")
                if not preview.exists():
                    dji.make_contact_sheet(selected, preview,
                                           max_images=min(48, len(selected)))
                self.key_label.set_image(preview)
            except Exception:
                if selected:
                    self.key_label.set_image(selected[0])
        else:
            self.param_hint.setText(
                f"将选用约 {info['total']} / 上限 {max_n} 张（正射 {info['nadir']} · "
                f"倾斜 {info['oblique']}）；按航段抽样，参数写入 options.json。")
            self.key_title.setText(
                f"影像总览 · {self.image_dir.name if self.image_dir else ''} · "
                f"{n_all} 张可见光")
            try:
                CACHE_DIR.mkdir(exist_ok=True)
                preview = CACHE_DIR / f"contact_{abs(hash(str(self.image_dir))) % 10**8}.jpg"
                if (not preview.exists() and self.image_dir
                        and self.image_dir.exists()):
                    dji.make_contact_sheet(self.visible_files, preview,
                                           max_images=36)
                if preview.exists():
                    self.key_label.set_image(preview)
            except Exception:
                pass

    def _toggle_advanced(self, checked: bool):
        self.adv_panel.setVisible(checked)
        self.adv_btn.setText("高级参数 ▾" if checked else "高级参数 ▸")

    def _tab_clicked(self):
        sender = self.sender()
        idx = 0 if sender is self.tab_model else (1 if sender is self.tab_raster else 2)
        self.tab_model.setChecked(idx == 0)
        self.tab_raster.setChecked(idx == 1)
        self.tab_images.setChecked(idx == 2)
        self.center_stack.setCurrentIndex(idx)
        self.model_bar.setVisible(idx == 0)
        self.raster_bar.setVisible(idx == 1)

    def _raster_changed(self, idx: int):
        run = self.current_run
        self._update_raster_info(idx)
        if not run:
            return
        path = ((run / "odm_dem" / "dsm_preview.png") if idx
                else (run / "odm_orthophoto" / "odm_orthophoto.png"))
        self.raster_label.set_image(path)

    def _update_raster_info(self, idx: int):
        report = getattr(self, "_report", {}) or {}
        info = (report.get("dsm") if idx else report.get("orthophoto")) or {}
        if not info.get("width"):
            self.raster_info.setText("ODM 风格栅格成果")
            return
        bounds = info.get("bounds") or {}
        cap = ""
        if bounds.get("resolution_capped"):
            cap = f" · 目标{bounds.get('requested_resolution_m', 0) * 100:.0f}cm·点距限制"
        self.raster_info.setText(
            f"{info['width']}×{info['height']} · "
            f"{info.get('resolution_m', 0) * 100:.1f}cm/px · "
            f"有效{(info.get('valid_ratio') or 0) * 100:.0f}%{cap}")

    def toggle_log(self):
        vis = not self.log_edit.isVisible()
        self.log_edit.setVisible(vis)
        self.log_btn.setText("日志 ▴" if vis else "日志 ▾")

    def _append_log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_edit.appendPlainText(f"[{ts}] {msg}")
        sb = self.log_edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _set_idle_state(self):
        self.header_status.setText("就绪")
        self.start_btn.setEnabled(self.image_dir is not None)
        self.start_btn.show()
        self.cancel_btn.hide()
        self.progress.setValue(0)
        self.progress_text.setText("0%")
        self.status_msg.setText("就绪：选择影像文件夹，然后开始建模")
        self.open_btn.setEnabled(self.current_run is not None)
        self.report_btn.setEnabled(self.current_run is not None)
        self.load_result_btn.setEnabled(True)
        self.stats_bar.setVisible(False)
        for c in self.stage_chips:
            c.set_state("pending")

    def _reset_run_ui(self):
        for c in self.stage_chips:
            c.set_state("pending")
        self.progress.setValue(0)
        self.progress_text.setText("0%")
        self.status_msg.setText("正在初始化…")
        self.header_status.setText("运行中")
        self.log_edit.clear()
        self.log_edit.setVisible(True)
        self.log_btn.setText("日志 ▴")
        self.model_stack.setCurrentIndex(0)
        self.tab_model.setChecked(True)
        self.tab_raster.setChecked(False)
        self.tab_images.setChecked(False)
        self.center_stack.setCurrentIndex(0)
        self.model_bar.setVisible(True)
        self.raster_bar.setVisible(False)
        self.placeholder_title.setText("正在构建三维模型")
        self.placeholder_sub.setText(
            "影像整理 → COLMAP SfM → OpenMVS CUDA 稠密 → ReconstructMesh 网格 → 真实影像纹理 → 正射/DSM\n"
            "GPU 会持续高负载；取消会立即终止后台进程")
        self.stats_bar.setVisible(False)
        self.texture_chk.setChecked(False)
        self.texture_chk.setEnabled(False)
        self.start_btn.hide()
        self.cancel_btn.show()
        self.cancel_btn.setText("取消")
        self.cancel_btn.setEnabled(True)
        self.open_btn.setEnabled(False)
        self.report_btn.setEnabled(False)
        self.load_result_btn.setEnabled(False)

    # ------------------------------------------------------------------
    def _collect_settings(self) -> Settings | None:
        if not self.image_dir or not self.image_dir.is_dir():
            return None
        quality = self._quality_key()
        self.output_root = _resolve_output_root(self.output_root)
        if hasattr(self, "out_edit"):
            self.out_edit.setText(str(self.output_root))
        settings = Settings.for_images(
            self.image_dir, self.output_root,
            max_images=int(self.image_spin.value()),
            quality=quality,
            run_dense=True,
            run_mesh=True,
        )
        settings.max_mesh_faces = int(self.mesh_size_spin.value())
        if hasattr(self, "mesh_style_combo"):
            settings.mesh_style = (
                "lod2" if self.mesh_style_combo.currentIndex() == 0 else "organic")
        else:
            settings.mesh_style = "lod2"
        if settings.mesh_style == "lod2":
            settings.lod_color_mode = "standard"
        if hasattr(self, "detail_chk"):
            settings.lod_detail = bool(self.detail_chk.isChecked())
        if hasattr(self, "win_source_combo"):
            settings.lod_window_source = (
                "photo" if self.win_source_combo.currentIndex() == 1 else "demo")
            settings.lod_detect_windows = settings.lod_window_source == "photo"
        if hasattr(self, "door_source_combo"):
            settings.lod_door_source = (
                "photo" if self.door_source_combo.currentIndex() == 1 else "demo")
            settings.lod_detect_doors = settings.lod_door_source == "photo"
        settings.ortho_resolution_cm = float(self.ortho_spin.value())
        settings.dem_resolution_cm = float(self.dem_spin.value())
        night_deblur = bool(self.night_deblur_check.isChecked())
        night_mask = bool(self.night_mask_check.isChecked())
        settings.night_mode = bool(night_deblur or night_mask)
        settings.force_prior_position = bool(self.prior_check.isChecked())
        if settings.night_mode:
            settings.apply_night_profile()
            # 三开关独立：档案默认之后以界面覆盖
            settings.night_deblur = night_deblur
            settings.night_mask = night_mask
            settings.force_prior_position = bool(self.prior_check.isChecked())
        else:
            settings.night_deblur = False
            settings.night_mask = False
            settings.sift_peak_threshold = 0.0045
        settings.use_gpu = bool(self.gpu_check.isChecked() and self.gpu_info.available)
        use_colmap = bool(self.cuda_sfm_check.isChecked()
                          and self.colmap_info.get("available"))
        use_openmvs = bool(self.cuda_sfm_check.isChecked()
                           and self.openmvs_info.get("available"))
        settings.use_cuda_sfm = use_colmap
        if use_openmvs:
            settings.mvs_backend = "openmvs"
        elif use_colmap:
            settings.mvs_backend = "colmap"
        else:
            settings.mvs_backend = "sweep"
        settings.openmvs_dir = str(self.openmvs_info.get("dir", ""))
        settings.texture_mesh = use_colmap
        settings.colmap_exe = str(self.colmap_exe or "")
        settings.export_b3dm = bool(self.b3dm_check.isChecked())
        settings.project_name = self.image_dir.name
        settings.max_concurrency = max(2, min(16, int(settings.max_images) // 6 + 4))
        return settings

    def start_reconstruction(self):
        if self._running or (self.worker is not None and self.worker.is_running()):
            return
        settings = self._collect_settings()
        if settings is None:
            QMessageBox.warning(self, "请选择影像文件夹",
                                "请先选择包含 DJI 可见光照片的文件夹。")
            return
        if not self.output_root.exists():
            try:
                self.output_root.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                QMessageBox.critical(self, "输出目录不可用", str(exc))
                return
        # 沙盒：弱方位过多时先警告（东/南缺斜视 → 立面空洞）
        if settings.quality == "sandbox" and self.visible_files:
            try:
                from recon import dji
                _, meta = dji.select_images(
                    self.visible_files, self.visible_meta,
                    max_images=int(settings.max_images), mode="sandbox")
                weak = list((dji.selection_summary(meta).get("yaw_coverage")
                             or {}).get("weak") or [])
            except Exception:
                weak = []
            if len(weak) >= 4:
                tip = "、".join(weak[:6])
                ans = QMessageBox.warning(
                    self, "倾斜覆盖不足，易出空洞",
                    f"当前拟用倾斜片在这些方位偏弱：{tip}\n\n"
                    "东/南等立面若无斜视对，OpenMVS 很容易出大洞。\n"
                    "建议：补飞对应朝向的倾斜带（勿只加正射张数），"
                    "或换含多朝向倾斜的数据集后再跑。\n\n"
                    "仍要继续建模吗？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if ans != QMessageBox.Yes:
                    return
        self._running = True
        self._reset_run_ui()
        for w in (self.choose_btn, self.quality_combo, self.mesh_style_combo, self.image_spin,
                  self.mesh_size_spin, self.ortho_spin, self.dem_spin, self.gpu_check,
                  self.cuda_sfm_check, self.b3dm_check, self.out_browse,
                  self.night_deblur_check, self.night_mask_check, self.prior_check):
            w.setEnabled(False)
        self._append_log("开始影像建模")
        self._append_log(f"影像文件夹：{settings.image_dir}")
        self._append_log(f"重建参数：{odm_options.summarize(settings)}")
        if settings.night_mode:
            self._append_log(
                f"夜间预处理：增强={settings.night_deblur}，mask={settings.night_mask}；"
                f"长边={settings.night_enhance_max_side}、缓存={settings.night_cache}、"
                f"SIFT peak={settings.sift_peak_threshold}、"
                f"邻域={settings.match_neighbors}、"
                f"稠密边={settings.mvs_max_image_size}、"
                f"views_fuse={settings.openmvs_views_fuse}")
        if settings.force_prior_position:
            self._append_log(
                f"位置先验：GPS/RTK 邻域匹配 + COLMAP position prior"
                f"（σ模式={settings.night_prior_sigma_mode if settings.night_mode else 'fixed'}，"
                f"基准σ={settings.prior_position_std_m:.2f} m）")
        if settings.use_cuda_sfm:
            self._append_log(f"CUDA COLMAP：{self.colmap_info.get('version', 'COLMAP CUDA')}")
        else:
            self._append_log("CUDA COLMAP：关闭（PyCOLMAP CPU）")
        if settings.mvs_backend == "openmvs":
            self._append_log(f"稠密 MVS：OpenMVS CUDA DensifyPointCloud｜"
                             f"{self.openmvs_info.get('dir', '')}")
            self._append_log("OpenMVS 稠密：48 张 1000px 实测约 40 秒；"
                             "随后 ReconstructMesh 建网格 + COLMAP 纹理映射")
        elif settings.mvs_backend == "colmap":
            self._append_log("稠密 MVS：COLMAP PatchMatch + 纹理映射；"
                             "48–80 张预计 15–25 分钟，GPU 会持续高负载")
        else:
            self._append_log("稠密 MVS：平面扫描（CPU/GPU）")
        if settings.use_gpu:
            self._append_log(f"GPU MVS：{self.gpu_info.short_name} "
                             f"(CUDA {self.gpu_info.cuda_version})")
        else:
            self._append_log("GPU MVS：关闭（使用 CPU）")
        self.worker = Worker(settings, self)
        self.worker.stage.connect(self._on_stage)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self._append_log)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.canceled.connect(self._on_canceled)
        self._cancel_started_at = 0.0
        if not self.worker.start():
            self._running = False
            self._restore_controls()
            self._set_idle_state()
            return
        QSettings(APP_NAME, APP_NAME).setValue("last_source", str(self.image_dir))

    def cancel_reconstruction(self):
        if self.worker is None or not self._running:
            return
        self._cancel_started_at = time.time()
        self.worker.kill()
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("正在终止…")
        self.status_msg.setText("正在终止后台进程…")
        self._append_log("请求取消，终止后台重建进程")
        QTimer.singleShot(2500, self._cancel_timeout)

    def _cancel_timeout(self):
        if self._running and self._cancel_started_at:
            if self.worker is not None:
                self.worker.kill()
                self.worker.wait_finished(400)
            self._on_canceled()

    @pyqtSlot(int, str, str)
    def _on_stage(self, index: int, title: str, sub: str):
        for i, chip in enumerate(self.stage_chips):
            if i < index:
                if chip.state not in ("done", "skipped", "error"):
                    chip.set_state("done")
            elif i == index:
                chip.set_state("active", sub or "进行中")
        self.header_status.setText(title)
        self.status_msg.setText(f"{title} · {sub}" if sub else title)
        if 0 <= index < len(WEIGHTS):
            self.progress.setValue(int(sum(WEIGHTS[:index]) * 100))
        self._append_log(f"== {title} ==")

    @pyqtSlot(int, str)
    def _on_progress(self, pct: int, msg: str):
        pct = max(0, min(100, pct))
        self.progress.setValue(pct)
        self.progress_text.setText(f"{pct}%")
        if msg:
            self.status_msg.setText(msg)

    @pyqtSlot(object)
    def _on_done(self, payload):
        self._running = False
        self.current_run = Path(str(payload.get("run_dir", "")))
        self._last_result = payload
        self._restore_controls()
        self.progress.setValue(100)
        self.progress_text.setText("100%")
        self.header_status.setText("完成")
        self.status_msg.setText(f"重建完成 · {self.current_run.name}")
        self.cancel_btn.hide()
        self.cancel_btn.setText("取消")
        self.start_btn.show()
        self.start_btn.setEnabled(True)
        self.open_btn.setEnabled(True)
        self.report_btn.setEnabled(True)
        try:
            self._load_viewer_data(self.current_run)
            self.key_label.set_image(self.current_run / "contact_sheet.jpg")
            self.key_title.setText(f"影像总览 · {self.current_run.name} · "
                                   f"{payload.get('selected', 0)} 张")
        except Exception as exc:
            self._append_log(f"载入成果失败：{exc}")
        self._append_log(f"完成，成果目录：{self.current_run}")
        self._log_sfm_diagnostics(payload)
        self._cleanup_worker()
        if self._closing:
            self._closing = False
            QTimer.singleShot(80, self.close)

    def _log_sfm_diagnostics(self, payload: dict | None = None):
        """空三注册率 / 未注册清单 / 补带提示。"""
        report = payload or {}
        sfm = report.get("sfm") or {}
        if not sfm and self.current_run:
            try:
                report = json.loads(
                    (self.current_run / "report.json").read_text(encoding="utf-8"))
                sfm = report.get("sfm") or {}
            except Exception:
                sfm = {}
        if not sfm:
            return
        reg = int(sfm.get("registered") or 0)
        total = int(sfm.get("total") or 0)
        rmse = sfm.get("camera_rmse_m")
        unreg = list(sfm.get("unregistered_names") or [])
        line = f"空三注册 {reg}/{total}"
        if sfm.get("georeferenced") and rmse is not None:
            line += f" · RMSE {float(rmse):.2f}m"
        self._append_log(line)
        if unreg:
            show = unreg[:12]
            more = len(unreg) - len(show)
            tail = f" …另有 {more} 张" if more > 0 else ""
            self._append_log("未注册：" + ", ".join(show) + tail)
            self._append_log("立面糊/缺块时优先补倾斜带，勿猛加正射张数。")
        coverage = report.get("coverage") or {}
        if not coverage and self.current_run:
            try:
                report2 = json.loads(
                    (self.current_run / "report.json").read_text(encoding="utf-8"))
                coverage = report2.get("coverage") or {}
            except Exception:
                coverage = {}
        weak = list(coverage.get("weak_azimuths") or [])
        reg_yaw = coverage.get("registered_yaw") or {}
        if reg_yaw.get("summary"):
            self._append_log(f"已注册倾斜航向：{reg_yaw['summary']}")
        if weak:
            self._append_log(
                "建议补 " + "、".join(weak) + " 倾斜带，勿猛加正射张数。")

    @pyqtSlot(str)
    def _on_failed(self, message: str):
        self._running = False
        self._restore_controls()
        for chip in self.stage_chips:
            if chip.state == "active":
                chip.set_state("error", "失败")
        self.header_status.setText("失败")
        self.cancel_btn.hide()
        self.cancel_btn.setText("取消")
        self.start_btn.show()
        self.start_btn.setEnabled(True)
        self.status_msg.setText(f"失败：{message[:200]}")
        self.progress_text.setText("—")
        self._append_log(f"错误：{message}")
        self._cleanup_worker()
        if self._closing:
            self._closing = False
            QTimer.singleShot(80, self.close)
            return
        QMessageBox.critical(self, "重建失败", message + "\n\n详细信息请查看运行日志。")

    @pyqtSlot()
    def _on_canceled(self):
        if not self._running:
            return
        self._running = False
        self._restore_controls()
        for chip in self.stage_chips:
            if chip.state == "active":
                chip.set_state("skipped", "已取消")
        self.header_status.setText("已取消")
        self.status_msg.setText("已取消建模，后台进程已终止")
        self.progress_text.setText("—")
        self.cancel_btn.hide()
        self.cancel_btn.setText("取消")
        self.start_btn.show()
        self.start_btn.setEnabled(True)
        self._append_log("建模已取消，后台进程已终止")
        self._cleanup_worker()
        if self._closing:
            self._closing = False
            QTimer.singleShot(80, self.close)

    def _restore_controls(self):
        for w in (self.choose_btn, self.quality_combo, self.mesh_style_combo, self.image_spin,
                  self.mesh_size_spin, self.ortho_spin, self.dem_spin,
                  self.b3dm_check, self.out_browse,
                  self.night_deblur_check, self.night_mask_check, self.prior_check):
            w.setEnabled(True)
        self.gpu_check.setEnabled(self.gpu_info.available)
        self.cuda_sfm_check.setEnabled(
            bool(self.colmap_info.get("available")
                 or self.openmvs_info.get("available")))
        self.load_result_btn.setEnabled(True)

    def _cleanup_worker(self):
        worker = self.worker
        self.worker = None
        if worker is not None:
            QTimer.singleShot(0, worker.deleteLater)

    # ------------------------------------------------------------------
    @staticmethod
    def _find_texture(run_dir: Path, report: dict) -> Path | None:
        atlas = str(((report.get("mesh") or {}).get("texture_atlas")) or "").strip()
        if atlas:
            p = Path(run_dir) / atlas
            if p.exists():
                return p
        for pat in ("odm_texturing/*_texture.png", "odm_texturing/*_texture.jpg",
                    "odm_texturing/textured/*.png", "odm_texturing/textured/*.jpg",
                    "odm_texturing/*.png",
                    "model_textured_texture.png", "*_texture.png", "*_texture.jpg"):
            files = sorted(Path(run_dir).glob(pat),
                           key=lambda q: q.stat().st_size, reverse=True)
            if files:
                return files[0]
        return None

    def _refresh_texture_status_label(self):
        if not self.texture_chk.isEnabled():
            return
        if self.viewer.has_texture():
            self.stat_labels["texture"].setText("纹理已加载")
        else:
            reason = self.viewer.texture_error() or "GPU 上传未完成"
            self.stat_labels["texture"].setText(f"纹理未加载：{reason[:80]}")

    def _load_viewer_data(self, run_dir: Path):
        data_path = run_dir / "viewer_data.npz"
        if not data_path.exists():
            raise RuntimeError(f"找不到 {data_path.name}")
        report = {}
        try:
            report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        except Exception:
            pass
        texture = self._find_texture(run_dir, report)
        with np.load(data_path, allow_pickle=False) as z:
            points = z["points"].copy() if "points" in z.files else np.zeros((0, 3))
            point_colors = (z["point_colors"].copy() if "point_colors" in z.files
                            else np.zeros((0, 3), np.uint8))
            mv = z["mesh_vertices"].copy() if "mesh_vertices" in z.files else None
            mt = z["mesh_triangles"].copy() if "mesh_triangles" in z.files else None
            mc = z["mesh_colors"].copy() if "mesh_colors" in z.files else None
            mn = z["mesh_normals"].copy() if "mesh_normals" in z.files else None
            muv = z["mesh_uvs"].copy() if "mesh_uvs" in z.files else None
            mflip = bool(int(z["mesh_uv_flip"][0])) if "mesh_uv_flip" in z.files else True
            cams = {}
            if "camera_centers" in z.files:
                cams = {
                    "centers": z["camera_centers"].copy(),
                    "forwards": (z["camera_forwards"].copy()
                                 if "camera_forwards" in z.files else None),
                    "ups": z["camera_ups"].copy() if "camera_ups" in z.files else None,
                }
        has_mesh = mt is not None and len(mt) > 0
        has_tex = bool(has_mesh and muv is not None and texture is not None
                       and len(muv) == len(mv))
        self.viewer.set_scene(points=points, point_colors=point_colors,
                              mesh_vertices=mv, mesh_triangles=mt,
                              mesh_colors=mc, mesh_normals=mn,
                              cameras=cams if cams else None,
                              mesh_uvs=muv if has_tex else None,
                              mesh_texture=texture if has_tex else None,
                              mesh_uv_flip=mflip)
        # 数据侧有 UV+纹理文件时就允许勾选；GPU 失败也保留控件，便于用户重试查看
        self.mesh_vis_chk.setEnabled(has_mesh)
        self.wire_chk.setEnabled(has_mesh)
        self.texture_chk.setEnabled(has_tex)
        self.texture_chk.setChecked(has_tex)
        self.viewer.set_show_texture(has_tex)
        if has_tex:
            # 真实纹理优先：默认显示纹理网格，点云作为可选参考
            self.mesh_vis_chk.setChecked(True)
            self.points_chk.setChecked(False)
            self.viewer.set_show_mesh(True)
            self.viewer.set_show_points(False)
            # --result can load before show(). initializeGL uploads the pending
            # scene once the widget owns a context. Qt texture creation before
            # that can cause a native access violation on Windows.
            if self.viewer.isValid():
                try:
                    self.viewer.makeCurrent()
                    try:
                        self.viewer.ensure_texture_uploaded()
                    finally:
                        self.viewer.doneCurrent()
                except Exception:
                    pass
            self.viewer.update()
        else:
            # 无照片图集时（含 LOD2 标准色）仍显示网格顶点色，而不是只看点云
            if has_mesh:
                self.mesh_vis_chk.setChecked(True)
                self.points_chk.setChecked(False)
                self.viewer.set_show_mesh(True)
                self.viewer.set_show_points(False)
            else:
                self.mesh_vis_chk.setChecked(False)
                self.points_chk.setChecked(True)
                self.viewer.set_show_mesh(False)
                self.viewer.set_show_points(True)
        self.viewer.set_show_trajectory(False)
        self.viewer.set_color_mode(self.color_combo.currentIndex())
        self.viewer.set_view("iso")
        self.model_stack.setCurrentIndex(1)
        self._tab_index(0)
        self.stats_bar.setVisible(True)
        self._report = report
        for chip in self.stage_chips:
            chip.set_state("done")
        dense_info = report.get("dense", {}) or {}
        if dense_info.get("error"):
            self.stage_chips[3].set_state("error", "回退稀疏")
        if not has_mesh:
            self.stage_chips[4].set_state("skipped", "未生成")
        if not (report.get("orthophoto", {}) or {}).get("width"):
            self.stage_chips[5].set_state("skipped", "未生成")
        self.progress.setValue(100)
        self.progress_text.setText("100%")

        pts_count = len(points)
        faces = len(mt) if mt is not None else 0
        self.stat_labels["points"].setText(f"点云 {pts_count:,}")
        self.stat_labels["faces"].setText(
            f"网格 {faces:,} 面" if faces else "网格 未生成")
        if has_tex:
            gpu_ok = False
            try:
                gpu_ok = bool(self.viewer.has_texture())
            except Exception:
                gpu_ok = False
            tex_err = ""
            try:
                tex_err = self.viewer.texture_error() if hasattr(self.viewer, "texture_error") else ""
            except Exception:
                tex_err = ""
            if gpu_ok:
                try:
                    from PIL import Image as _Image
                    with _Image.open(texture) as _im:
                        tw, th = _im.size
                    self.stat_labels["texture"].setText(f"纹理 {max(tw, th)}")
                except Exception:
                    self.stat_labels["texture"].setText("纹理 已生成")
            elif not self.viewer.isValid():
                self.stat_labels["texture"].setText("纹理加载中")
                QTimer.singleShot(250, self._refresh_texture_status_label)
            else:
                reason = (tex_err or "GPU 上传失败").strip()
                # 截断过长路径/堆栈，状态栏只保留可读短句
                if len(reason) > 80:
                    reason = reason[:77] + "..."
                msg = f"纹理未加载：{reason}"
                self.stat_labels["texture"].setText(msg)
                try:
                    self.status_msg.setText(msg)
                except Exception:
                    pass
                self._append_log(msg)
                # 延迟再查一次（paintGL 可能稍后才上传）
                QTimer.singleShot(250, self._refresh_texture_status_label)
        else:
            sampled = (report.get("mesh") or {}).get("texture_backend") == "photo_colors"
            self.stat_labels["texture"].setText(
                "照片取色（分组材质）" if sampled else "标准色（无照片图集）")
        ortho = report.get("orthophoto", {}) or {}
        dsm = report.get("dsm", {}) or {}
        if ortho.get("width"):
            self.stat_labels["ortho"].setText(
                f"正射 {ortho['width']}×{ortho['height']}")
        else:
            self.stat_labels["ortho"].setText("正射 未生成")
        if dsm.get("width"):
            self.stat_labels["dsm"].setText(
                f"DSM {dsm.get('resolution_m', 0) * 100:.0f}cm")
        else:
            self.stat_labels["dsm"].setText("DSM 未生成")
        elapsed = report.get("elapsed_sec")
        if elapsed:
            self.stat_labels["time"].setText(f"耗时 {elapsed / 60:.1f} min")
        geo = (report.get("geo") or {})
        if geo.get("georeferenced"):
            self.stat_labels["scale"].setText(f"RTK 对齐 {geo.get('camera_rmse', 0):.2f}m")
        else:
            self.stat_labels["scale"].setText("尺度 相对")
        # 正射/DSM 预览
        ortho_png = run_dir / "odm_orthophoto" / "odm_orthophoto.png"
        dsm_png = run_dir / "odm_dem" / "dsm_preview.png"
        self.raster_label.set_image(ortho_png if ortho_png.exists() else dsm_png)
        self.raster_combo.setCurrentIndex(0 if ortho_png.exists() else 1)
        self._update_raster_info(self.raster_combo.currentIndex())
        self.key_title.setText(f"影像总览 · {run_dir.name}")
        stages = report.get("stages", {}) or {}
        if stages:
            self._append_log("阶段耗时：SfM {:.1f} min · MVS {:.1f} min · Mesh {:.1f} min".format(
                float(stages.get("sfm", 0)) / 60,
                float(stages.get("dense", 0)) / 60,
                float(stages.get("mesh", 0)) / 60))
        backend = (report.get("sfm") or {}).get("backend")
        if backend:
            self._append_log(f"SfM 后端：{backend}")
        b3dm_info = report.get("b3dm") or {}
        if b3dm_info:
            self._append_log(f"单瓦片 3D Tiles：3dtiles/tileset.json + model.b3dm "
                             f"({b3dm_info.get('bytes', 0) / 1024 / 1024:.1f} MB)")
        self._append_log(f"加载查看器：{pts_count:,} 点，{faces:,} 面")

    def _tab_index(self, idx: int):
        self.tab_model.setChecked(idx == 0)
        self.tab_raster.setChecked(idx == 1)
        self.tab_images.setChecked(idx == 2)
        self.center_stack.setCurrentIndex(idx)
        self.model_bar.setVisible(idx == 0)
        self.raster_bar.setVisible(idx == 1)

    def load_result_dialog(self):
        if self._running:
            QMessageBox.information(self, "正在重建",
                                    "请先等待重建结束或点击取消，再切换历史成果。")
            return
        d = QFileDialog.getExistingDirectory(self, "选择成果目录", str(self.output_root))
        if not d:
            return
        rd = Path(d)
        if not (rd / "viewer_data.npz").exists():
            candidates = sorted(
                [p for p in rd.iterdir()
                 if p.is_dir() and (p / "viewer_data.npz").exists()],
                key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                rd = candidates[0]
            else:
                QMessageBox.warning(self, "不是有效的成果目录",
                                    "该目录内没有 viewer_data.npz。\n"
                                    "请选择单次重建生成的子目录。")
                return
        self.current_run = rd
        self.open_btn.setEnabled(True)
        self.report_btn.setEnabled(True)
        try:
            self._load_viewer_data(rd)
        except Exception as exc:
            QMessageBox.critical(self, "载入成果失败", f"{rd}\n\n{exc}")
            self._append_log(f"载入历史成果失败：{exc}")
            return
        self.key_label.set_image(rd / "contact_sheet.jpg")
        self.header_status.setText("已载入成果")
        self.status_msg.setText(f"已载入历史成果：{rd.name}")
        self.start_btn.setEnabled(self.image_dir is not None)

    def open_output(self):
        target = self.current_run if self.current_run else self.output_root
        if target and target.exists():
            os.startfile(str(target))
        else:
            QMessageBox.information(self, "暂无成果", "还没有可打开的输出目录。")

    def open_report(self):
        if not self.current_run:
            return
        pdf = self.current_run / "odm_report" / "report.pdf"
        html = self.current_run / "odm_report" / "report.html"
        target = pdf if pdf.exists() else (html if html.exists() else None)
        if target is None:
            QMessageBox.information(self, "暂无报告", "该成果目录下没有 report.pdf / report.html。")
            return
        os.startfile(str(target))


# ----------------------------------------------------------------------
def _check_environment() -> str | None:
    missing = []
    for mod, label in (("cv2", "opencv-python"), ("pycolmap", "pycolmap"),
                       ("open3d", "open3d"), ("PyQt5", "PyQt5"),
                       ("OpenGL", "PyOpenGL")):
        try:
            __import__(mod)
        except Exception:
            missing.append(label)
    if missing:
        return ("缺少依赖：" + "、".join(missing) +
                "\n请使用 run_app.bat 启动，或按 README.md 配置 Python 3.12 环境。")
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="odmplan ODM 风格影像三维建模")
    parser.add_argument("--images", help="启动时载入的影像文件夹")
    parser.add_argument("--result", help="启动时载入的成果目录（含 viewer_data.npz）")
    parser.add_argument("--screenshot", help="渲染窗口截图到指定 PNG 后退出（调试用）")
    parser.add_argument("--screenshot-delay", type=int, default=2200)
    parser.add_argument("--tab", type=int, default=-1,
                        help="启动时切到页签：0 模型 / 1 正射与 DSM / 2 影像")
    parser.add_argument("--raster", type=int, default=-1,
                        help="正射页显示：0 正射影像 / 1 DSM 晕渲")
    parser.add_argument("--view", default="", choices=["", "iso", "front", "side", "top"],
                        help="启动时的查看器视角")
    parser.add_argument("--autorun", action="store_true", help="载入影像后立即开始建模")
    args, qt_args = parser.parse_known_args(argv)

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    fmt.setSwapBehavior(QSurfaceFormat.DoubleBuffer)
    QSurfaceFormat.setDefaultFormat(fmt)

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication([sys.argv[0]] + list(qt_args))
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 9))

    err = _check_environment()
    if err:
        QMessageBox.critical(None, "环境不完整", err)
        return 2

    win = MainWindow()
    win._initial_tab = int(args.tab)
    if args.images:
        win.load_images(args.images, silent=True)
    if args.result:
        win.current_run = Path(args.result)
        win.open_btn.setEnabled(True)
        win.report_btn.setEnabled(True)
        try:
            win._load_viewer_data(Path(args.result))
            win.key_label.set_image(Path(args.result) / "contact_sheet.jpg")
            win.header_status.setText("已载入成果")
            win.status_msg.setText(f"已载入：{Path(args.result).name}")
        except Exception as exc:
            QMessageBox.warning(win, "载入成果失败", str(exc))
    if args.tab >= 0:
        win._tab_index(max(0, min(2, int(args.tab))))
    if args.raster >= 0:
        win.raster_combo.setCurrentIndex(0 if args.raster == 0 else 1)
    if args.view:
        win.viewer.set_view(args.view)
        win.view_combo.setCurrentIndex(["iso", "front", "side", "top"].index(args.view))
    win.show()
    if args.autorun:
        QTimer.singleShot(800, win.start_reconstruction)
    if args.screenshot:
        def snap():
            img = win.grab()
            if img.isNull() or img.width() == 0:
                img = app.primaryScreen().grabWindow(win.winId())
            img.save(args.screenshot)
            print("screenshot saved:", args.screenshot, img.size())
            app.quit()
        QTimer.singleShot(max(300, args.screenshot_delay), snap)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
