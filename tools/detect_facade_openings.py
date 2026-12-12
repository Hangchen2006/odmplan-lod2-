"""Run the installed open-vocabulary detector on independent facade views."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from door_detect_1f import Detector


def _edge_supported(samples, index, minimum):
    for j in range(max(3, index - 5), min(index + 6, samples.shape[1] - 4)):
        contrast = samples[:, j + 1:j + 4].mean(1) - samples[:, j - 3:j].mean(1)
        median = np.median(contrast)
        if abs(median) >= minimum and np.mean(np.sign(median) * contrast > 2) >= .70:
            return True
    return False


def _shutters(image, detector):
    rows, width = image.shape[:2]
    y0, y1 = round(rows * .16), round(rows * .84)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    starts = {*range(0, max(1, width - 210), 97), max(0, width - 210)}
    output = []
    for x0 in sorted(starts):
        crop = image[y0:y1, x0:x0 + 210]
        for (l, t, r, b), score, label in detector.run(
                crop, ["roller shutter door", "closed garage door"], box_thr=.27):
            if not (3 < l < r < crop.shape[1] - 3 and 3 < t < b < crop.shape[0] - 3):
                continue
            box = [l + x0, t + y0, r + x0, b + y0]
            left, top, right, bottom = map(round, box)
            dx, dy = round(.15 * (right - left)), round(.15 * (bottom - top))
            side = gray[top + dy:bottom - dy, :]
            cross = gray[:, left + dx:right - dx].T
            if min(len(side), len(cross)) < 20:
                continue
            if (all(_edge_supported(side, x, 5) for x in (left, right))
                    and _edge_supported(cross, top, 3)
                    and _edge_supported(cross, bottom, 22)):
                output.append((box, score, label))
    return output


def main(directory: Path) -> None:
    detector = Detector("dino")
    ground_tiles = set(json.loads((directory / "ground_tiles.json").read_text(encoding="utf-8")))
    output = {}
    paths = sorted(directory.glob("view_*.jpg")) + sorted(directory.glob("shutter_*.jpg"))
    for path in paths:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        if path.stem.startswith("shutter_"):
            output[path.stem] = {"door": _shutters(image, detector)}
            continue
        output[path.stem] = {
            "window": detector.run(image, ["window"], box_thr=0.28)}
        if path.stem in ground_tiles:
            output[path.stem]["door"] = detector.run(
                image, ["door", "roll-up garage door", "building entrance"], box_thr=0.24)
    (directory / "detections.json").write_text(json.dumps(output), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
