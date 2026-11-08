# -*- coding: utf-8 -*-
"""无界面重建入口（由 GUI 作为独立进程启动）。

独立进程的意义：COLMAP / PyTorch 的 C++ 调用不可中断，取消时直接结束进程树，
避免 GPU 显存与数据库句柄残留。事件按行以 ``@@`` 前缀输出 JSON。
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recon.config import Settings          # noqa: E402
from recon.pipeline import ReconstructionPipeline   # noqa: E402

EVENT_PATH: Path | None = None


def emit(obj: dict):
    line = "@@" + json.dumps(obj, ensure_ascii=False) + "\n"
    try:
        sys.stdout.write(line)
        sys.stdout.flush()
    except Exception:
        pass
    if EVENT_PATH is not None:
        try:
            with open(EVENT_PATH, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass


def main(job_path: str) -> int:
    try:
        data = json.loads(Path(job_path).read_text(encoding="utf-8"))
        for key in ("image_dir", "output_root"):
            if data.get(key):
                data[key] = Path(data[key])
        data.pop("video_path", None)
    except Exception as exc:
        emit({"type": "failed", "message": f"任务参数读取失败：{exc}"})
        return 2

    try:
        settings = Settings(**data)
    except Exception as exc:
        emit({"type": "failed", "message": f"任务参数无效：{exc}"})
        return 2

    try:
        pipeline = ReconstructionPipeline(
            settings,
            on_stage=lambda i, t, sub="": emit({"type": "stage", "index": int(i),
                                                "title": str(t), "sub": str(sub)}),
            on_progress=lambda pct, msg="": emit({"type": "progress", "pct": int(pct),
                                                  "message": str(msg)}),
            on_log=lambda m: emit({"type": "log", "message": str(m)}),
        )
        result = pipeline.run()
        emit({
            "type": "done",
            "run_dir": str(result.run_dir),
            "selected": int(result.capture.selected_count),
            "visible": int(result.capture.visible_count),
            "thermal": int(result.capture.thermal_count),
            "rtk_count": int(result.capture.rtk_count),
            "orthophoto": bool(result.orthophoto),
            "dsm": bool(result.dsm),
            "mesh": bool(result.mesh),
        })
        return 0
    except Exception as exc:
        traceback.print_exc()
        emit({"type": "failed", "message": (str(exc) + "\n" + traceback.format_exc())[-4000:]})
        return 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if len(sys.argv) not in (2, 3):
        emit({"type": "failed", "message": "用法：job_runner.py <job.json> [events.jsonl]"})
        sys.exit(2)
    if len(sys.argv) == 3:
        EVENT_PATH = Path(sys.argv[2])
        EVENT_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVENT_PATH.write_text("", encoding="utf-8")
    sys.exit(main(sys.argv[1]))
