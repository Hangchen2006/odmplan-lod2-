"""Compare two sets of industrial openings in the same metric model frame."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def centers(wall):
    origin = np.asarray(wall["start_xz"], dtype=float)
    direction = np.asarray(wall["end_xz"]) - origin
    direction /= np.linalg.norm(direction)
    result = {}
    for index, opening in enumerate(wall["openings"]):
        if opening["kind"] == "window":
            u, h, right, top = opening["bounds"]
            pos = origin + direction * ((u + right) / 2)
            result[index] = np.array([*pos, wall["ground_y"] + (h + top) / 2])
    return result


def compare(old, new, tolerance=1.0):
    """Maximize matches within tolerance, then minimize total distance."""
    def group(walls):
        return {(w["building"], w["edge"]): centers(w) for w in walls}

    first, second = group(old), group(new)
    for key in sorted(first.keys() | second.keys()):
        a, b = first.get(key, {}), second.get(key, {})
        matches = {}
        if a and b:
            delta = np.array(list(a.values()))[:, None] - np.array(list(b.values()))
            distances = np.linalg.norm(delta, axis=2)
            penalty = (min(distances.shape) + 1) * tolerance + 1
            rows, cols = linear_sum_assignment(np.where(distances <= tolerance, distances, penalty))
            matches = {list(a)[i]: list(b)[j] for i, j in zip(rows, cols)
                       if distances[i, j] <= tolerance}
        for i, pos in a.items():
            j = matches.get(i)
            yield (*key, i, j, np.linalg.norm(pos - b[j]) if j is not None else None)
        for j in b:
            if j not in matches.values():
                yield (*key, None, j, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = [json.loads(p.read_text(encoding="utf-8")) for p in (args.old, args.new)]
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["building", "edge", "old_index", "new_index", "distance_m"])
        writer.writerows(compare(*data))


if __name__ == "__main__":
    main()
