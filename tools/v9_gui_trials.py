"""Isolated Qt button runs for V9, with a fresh process and output per trial."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from tools.check_v9_inputs import ROOT, MANIFEST, inventory, digest

CASES = {"factory": ("工厂图", 0), "clinic": ("校医院", 1), "night": ("夜景图", 1)}


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, default=str, indent=2), encoding="utf8")


def trial(folder, case):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import app
    from PyQt5.QtCore import QSettings, QTimer
    from PyQt5.QtWidgets import QApplication, QMessageBox
    qt = QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    app.QSettings = lambda *_: QSettings(str(folder/"qt.ini"), QSettings.IniFormat)
    name, quality = CASES[case]
    photos = ROOT/"三维建模"/name
    expected = json.loads(MANIFEST.read_text(encoding="utf8"))["datasets"][name]
    if inventory(photos) != expected:
        raise ValueError("Input digest mismatch")
    win = app.MainWindow()
    win.output_root = folder
    win.load_images(photos, silent=True)
    win.quality_combo.setCurrentIndex(quality)
    win.mesh_style_combo.setCurrentIndex(0)
    win.detail_chk.setChecked(True)
    win.win_source_combo.setCurrentIndex(0)
    win.door_source_combo.setCurrentIndex(1)
    win.image_spin.setValue(expected["images"])
    win.night_deblur_check.setChecked(case=="night")
    win.night_mask_check.setChecked(case=="night")
    win.prior_check.setChecked(False)
    settings = win._collect_settings()
    if settings.max_images != expected["images"] or settings.output_root.resolve() != folder:
        raise ValueError("Unexpected image limit or output directory")
    save(folder/"settings.json",vars(settings))
    print(case, settings.max_images, settings.quality, settings.mvs_backend, flush=True)

    def abort(message):
        print(message, flush=True)
        save(folder/"status.json",dict(ok=False,error=message))
        qt.exit(1)

    # The offscreen plugin may crash in QMessageBox.showEvent before the
    # polling timer can see it. Record the worker failure without a modal loop.
    def critical(parent, title, message, *args, **kwargs):
        abort(f"{title} {message}")
        return QMessageBox.Ok
    QMessageBox.critical = critical

    def inspect():
        for widget in qt.topLevelWidgets():
            if isinstance(widget,QMessageBox) and widget.isVisible():
                msg = widget.text()
                widget.reject()
                abort(msg)

    def finish(payload):
        try:
            run = Path(payload["run_dir"]).resolve()
            if run.parent != folder:
                raise RuntimeError("Unexpected run directory")
            other = app.MainWindow()
            other._load_viewer_data(run)
            save(folder/"status.json",dict(ok=True,run=run.name,history_reloaded=True))
            print("reloaded", run, flush=True)
            qt.exit(0)
        except Exception:
            abort(traceback.format_exc())

    def start():
        win.start_btn.click()
        if not win._running or win.worker is None:
            abort("Start did not launch worker")
            return
        win.worker.log.connect(lambda msg: print(msg,flush=True))
        win.worker.done.connect(finish)
        win.worker.failed.connect(abort)
        win.worker.canceled.connect(lambda: abort("Cancelled"))

    timer = QTimer()
    timer.timeout.connect(inspect)
    timer.start(500)
    QTimer.singleShot(0,start)
    return qt.exec_()


def run(root):
    files = [ROOT/"app.py", *sorted((ROOT/"recon").rglob("*.py")), *sorted((ROOT/"odmcompat").rglob("*.py")),
             *sorted((ROOT/"tools").glob("*.py"))]
    fingerprints = {str(f.relative_to(ROOT)):digest(f) for f in files}
    plan = dict(cases=CASES, repeats=3, iou=.95, inputs=json.loads(MANIFEST.read_text(encoding="utf8")),
                python=sys.executable, files=fingerprints)
    root.mkdir(exist_ok=True, parents=True)
    manifest = root/"plan.json"
    if not manifest.exists():
        save(manifest,plan)
        with (root/"changes.patch").open("wb") as diff:
            subprocess.run(["git","diff","HEAD","--","app.py","recon","odmcompat","tools"],stdout=diff,check=True)
    elif json.loads(manifest.read_text(encoding="utf8")) != json.loads(json.dumps(plan)):
        raise ValueError("Changed source or plan. Use a fresh directory.")
    for n in range(1,plan["repeats"]+1):
        for case in CASES:
            folder = root/f"{case}_{n}"
            if (folder/"exit.json").exists():
                continue
            if shutil.disk_usage(root).free < 12*1024**3:
                raise RuntimeError("Insufficient free space")
            if any(digest(ROOT/f)!=v for f,v in fingerprints.items()):
                raise RuntimeError("Source changed during run")
            folder.mkdir()
            print(datetime.now(),folder,flush=True)
            with (folder/"gui.log").open("xb") as log:
                code = subprocess.call([sys.executable,"-u","-m","tools.v9_gui_trials",str(folder),
                                        "--case",case],stdout=log,stderr=subprocess.STDOUT)
            save(folder/"exit.json",dict(code=code,finished=datetime.now()))
            print(datetime.now(),case,code,flush=True)
            if code and not (folder/"settings.json").exists():
                raise RuntimeError("GUI setup failed")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--case",choices=CASES)
    args=parser.parse_args()
    os.chdir(ROOT)
    if args.case:
        sys.exit(trial(args.root.resolve(),args.case))
    run(args.root.resolve())
