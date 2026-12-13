"""Offline V9 facade review. Does not run reconstruction or change source runs."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.check_v9_inputs import ROOT, MANIFEST, digest

IOU = 0.50
MAX_DEPTH = 0.75
MIN_COS = np.cos(np.deg2rad(10))
KINDS = ("door", "window")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def panels(obj):
    """The project exports each rectangular glass/door panel as two adjacent triangles."""
    vertices, groups = [], defaultdict(list)
    material = ""
    for line in obj.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            vertices.append(list(map(float, t[1:4])))
        elif t[0] == "usemtl":
            material = t[1]
        elif t[0] == "f" and re.fullmatch(r"(door|glass)(_b[0-9]+)?", material):
            groups[material].append([int(i.split("/")[0]) - 1 for i in t[1:]])
    result = []
    for name, faces in groups.items():
        if len(faces) % 2 or any(len(f) != 3 for f in faces):
            raise ValueError(f"门窗三角面不成对 {name}")
        for i, quad in enumerate(np.asarray(vertices)[faces].reshape(-1, 6, 3)):
            pts = np.unique(quad, axis=0)
            if len(pts) != 4 or not np.isfinite(pts).all():
                raise ValueError(f"门窗面不是四角矩形 {name} {i}")
            n = np.cross(quad[1]-quad[0], quad[2]-quad[0])[[0, 2]]
            if np.linalg.norm(n) < 1e-8:
                raise ValueError("无效门窗法向")
            n /= np.linalg.norm(n)
            axis = np.array([-n[1], n[0]])
            center = pts.mean(axis=0)
            width = np.ptp(pts[:, [0, 2]] @ axis)
            height = np.ptp(pts[:, 1])
            if min(width, height) <= 0:
                raise ValueError("门窗尺寸无效")
            result.append(dict(id=f"{name}_{i:04}", kind="door" if name.startswith("door") else "window",
                               center=center.tolist(), axis=axis.tolist(), width=float(width),
                               height=float(height)))
    return result


def factory_rows(run):
    review = ROOT / "docs/v9_factory_review.csv"
    with review.open(encoding="utf-8-sig") as stream:
        info = {row["reference_id"]: row for row in csv.DictReader(stream)}
    evidence = run / "odm_texturing/facade_evidence"
    for wall in read(evidence / "openings.json"):
        key = "b{}_e{}".format(wall["building"], wall["edge"])
        a = np.array(wall["start_xz"])
        axis = np.array(wall["end_xz"]) - a
        axis /= np.linalg.norm(axis)
        for i, item in enumerate(wall["openings"]):
            uid = f"{key}_{i:03}"
            meta = info.pop(uid)
            if meta["kind"] != item["kind"]:
                raise ValueError(uid)
            views = []
            for v in item["views"]:
                tile = evidence / "views" / (v["tile"] + ".jpg")
                views.append(dict(photo=v["image"], url=tile.resolve().as_uri(), box=v["box_px"]))
            yield dict(id=uid, wall=key, kind=item["kind"], method=meta["v8_method"],
                       origin=[a[0], wall["ground_y"], a[1]], axis=axis.tolist(),
                       bounds=item["bounds"], views=views, status=meta["review_status"],
                       reviewer=meta["reviewer"], notes=meta["notes"], canopy="")
    if info:
        raise ValueError("工厂复核表包含无对应记录的候选")


def corners(row):
    a = np.asarray(row["origin"], float)
    u, v = row["axis"]
    l, b, r, t = row["bounds"]
    return a + np.array([[x*u, y, x*v] for x in (l, r) for y in (b, t)])


def projected_rows(obj, camera_file, photos):
    from recon.lod2_ortho_tex import project_points
    from recon.mvs import _rot_align_up

    rows, planes = [], {}
    for p in panels(obj):
        a = np.asarray(p["center"])
        u, v = p["axis"]
        normal = np.array([v, 0, -u])
        plane = tuple(np.round([u, v, a @ normal], 2))
        wall, origin = planes.setdefault(plane, (f"plane_{len(planes):03}", a))
        x = (a-origin) @ [u, 0, v]
        y = a[1]-origin[1]
        w, h = p["width"]/2, p["height"]/2
        rows.append(dict(id=p["id"], kind=p["kind"], wall=wall, origin=origin.tolist(),
                         axis=p["axis"], bounds=[x-w, y-h, x+w, y+h], views=[],
                         method="model_projection", status="pending", reviewer="", notes="", canopy=""))
    if not rows:
        return rows
    # Both historical reconstructions use ENU up, viewer meshes use Y-up.
    rot = _rot_align_up(np.array([0., 0., 1.]))
    pts = np.array([corners(row) for row in rows]) @ rot
    normals = np.array([[r["axis"][1], 0, -r["axis"][0]] for r in rows]) @ rot
    for cam in read(camera_file):
        if cam["name"] not in photos:
            continue
        diff = np.array(cam["center"]) - pts.mean(axis=1)
        cos = (diff * normals).sum(axis=1) / np.maximum(np.linalg.norm(diff, axis=1), 1e-6)
        x, y, _, valid = project_points(pts.reshape(-1, 3), cam)
        w, h = cam["width"], cam["height"]
        x, y = x.reshape(-1, 4), y.reshape(-1, 4)
        for i in np.flatnonzero((cos > .25) & valid.reshape(-1, 4).all(axis=1)):
            box = [x[i].min(), y[i].min(), x[i].max(), y[i].max()]
            if min(box[:2]) < 0 or box[2] >= w or box[3] >= h:
                continue
            area = np.ptp(x[i]) * np.ptp(y[i])
            if area >= 64:
                rows[i]["views"].append(dict(photo=cam["name"], box=box, size=[w, h],
                                             score=area*cos[i]))
    for row in rows:
        row["views"] = sorted(row["views"], key=lambda v: -v["score"])[:3]
    return rows


def prepare(out):
    from tools.check_v9_inputs import main as check
    check()
    archive = ROOT / "output"
    factory = archive / "factory_v8"
    medical = archive / "materials/medical"
    cams = next(archive.glob("_gui_industrial_facades_20261210_214803/medical/*/openmvs/dense_cameras.json"))
    night = next((archive / "rc12/final").glob("*/openmvs/dense_cameras.json"))
    template = Path(__file__).with_name("v9_review.html").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=False)
    for tag, name, run, camera in [("factory", "工厂图", factory, None),
                                    ("medical", "校医院", medical, cams),
                                    ("night", "夜景图", night.parents[1], night)]:
        photos = {p.name: p.as_uri() for p in sorted((ROOT/"三维建模"/name).iterdir())
                  if p.suffix.lower() in (".jpg", ".jpeg")}
        obj = run / "odm_texturing/model_detailed.obj"
        rows = list(factory_rows(run)) if camera is None else projected_rows(obj, camera, photos)
        data = dict(dataset=name, tag=tag, rows=rows, photos=photos, obj_sha256=digest(obj),
                    inputs=read(MANIFEST)["datasets"][name], complete=False, reviewer="")
        data["seed"] = fingerprint(data)
        save(out / (tag+".json"), data)
        payload = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
        (out / (tag+".html")).write_text(template.replace("__DATA__", payload), encoding="utf-8")
        print(tag, len(rows), "具备候选视图", sum(bool(r["views"]) for r in rows))
    index_page(out)


def index_page(out):
    links = []
    for tag in ("factory", "medical", "night"):
        data = read(out / (tag + ".json"))
        rows = data["rows"]
        links.append(f'<a href="{tag}.html"><b>{escape(data["dataset"])} →</b>'
                     f'<span>{len(data["photos"])} 张原图</span>'
                     f'<span>{len(rows)} 项候选</span>'
                     f'<span>{sum(bool(r["views"]) for r in rows)} 项有候选视图</span></a>')
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>V9 · 人工标注</title>
<style>body{margin:8vh auto;max-width:900px;padding:0 20px;background:#f1f5f6;color:#163842;
font:16px/1.8 "Microsoft YaHei",sans-serif}small{color:#087562;font-weight:bold}
a{background:white;display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;
margin:16px 0;padding:24px;border-radius:12px;color:#24434c;text-decoration:none}
b{color:#087562}a:hover{outline:2px solid #087562}h1{margin:4px 0}</style>
<small>V9　/　第一阶段</small><h1>逐面核对可见门窗</h1>
<p>工厂以 V8 为候选。校医院、夜景采用历史模型投影，可能含示意窗和遮挡。
请独立查看原图，按真实构件补漏、去重。未核实的候选不能用于计算召回率。</p>"""
    page += "".join(links)
    page += """<p>逐项记录后导出 JSON。复核进度保存在本机浏览器，换设备或浏览器时需导入。
查漏完成并署名后再冻结。无候选视图仅表示现有投影未通过筛选。</p></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")


def comparison_page(out, report):
    """Keep historical mismatches separate from the independent review index."""
    lines = []
    for d in report["details"]:
        if d["outcome"] != "extra" or not d["nearest"]:
            continue
        uid = escape(d["nearest"])
        lines.append(f'<li><a href="factory.html#{uid}">{uid}</a>　'
                     f'{escape(d["prediction"])}　IoU {d["iou"]:.3f}</li>')
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>工厂差异复核</title>
<style>body{margin:8vh auto;max-width:780px;color:#163842;font:17px/2 sans-serif}
a{color:#067664}</style><h1>工厂自动结果与 V8 的局部差异</h1>
<p>以下自动面板未达到一对一匹配门槛，但与对照框有重叠。点击编号查看原始候选。
仅供差异分析，请独立标注，不据此调整真值。</p>"""
    with out.open("x", encoding="utf-8") as stream:
        stream.write(page + "<ul>" + "".join(lines) + "</ul></html>")


def validate(seed, data):
    if fingerprint({k: v for k, v in seed.items() if k != "seed"}) != seed["seed"]:
        raise ValueError("初始清单已变化")
    if any(data[k] != seed[k] for k in ("seed", "dataset", "photos", "inputs", "obj_sha256", "tag")):
        raise ValueError("不是同一套复核清单")
    if data["complete"] is not True or not data["reviewer"].strip():
        raise ValueError("须先逐面查漏并署名")
    original = {r["id"]: r for r in seed["rows"]}
    seen = set()
    for row in data["rows"]:
        uid = row["id"]
        if not uid.strip() or uid in seen or not row["wall"].strip() or row["kind"] not in KINDS:
            raise ValueError(f"编号或类别无效 {uid}")
        seen.add(uid)
        if row["status"] not in ("confirmed", "inferred", "occluded", "rejected") or not row["reviewer"].strip():
            raise ValueError(f"未完成复核 {uid}")
        before = original.get(uid)
        changed = not before or any(row[k] != before[k] for k in ("wall","origin","axis","kind","bounds"))
        if (changed or row["status"] != "confirmed" or row["kind"] == "door") and not row["notes"].strip():
            raise ValueError(f"须记录增改、门洞或排除依据 {uid}")
        if row["status"] == "confirmed":
            if row.get("evidence") not in seed["photos"]:
                raise ValueError(f"须选择核实原图 {uid}")
            l, b, r, t = row["bounds"]
            if (len(row["origin"]) != 3 or len(row["axis"]) != 2 or l >= r or b >= t or
                    not np.isclose(np.linalg.norm(row["axis"]), 1) or not np.isfinite(corners(row)).all()):
                raise ValueError(f"定位无效 {uid}")
    if not set(original) <= seen:
        raise ValueError("不能删除初始候选，请标记排除原因")
    confirmed = [r for r in data["rows"] if r["status"] == "confirmed"]
    candidates = []
    for row in confirmed:
        l, b, r, t = row["bounds"]
        candidates.append(dict(center=corners(row).mean(axis=0), axis=row["axis"],
                               width=r-l, height=t-b))
    for i, j in zip(*np.where(np.triu(overlaps(confirmed, candidates), 1) >= .85)):
        raise ValueError(f"疑似重复标注 {confirmed[i]['id']} / {confirmed[j]['id']}")


def freeze(seed, data, output):
    validate(seed, data)
    payload = dict(review=data, iou=IOU, max_depth=MAX_DEPTH, min_cos=float(MIN_COS))
    save(output, dict(payload, sha256=fingerprint(payload)))


def verified(seed, lock):
    payload = {k: v for k, v in lock.items() if k != "sha256"}
    if (fingerprint(payload) != lock["sha256"] or
            (lock["iou"], lock["max_depth"], lock["min_cos"]) != (IOU, MAX_DEPTH, MIN_COS)):
        raise ValueError("冻结标注或阈值已变化")
    validate(seed, lock["review"])
    return lock["review"]


def overlaps(refs, predicted):
    result = np.zeros((len(refs), len(predicted)))
    if not predicted:
        return result
    centers = np.array([p["center"] for p in predicted])
    axes = np.array([p["axis"] for p in predicted])
    widths = np.array([p["width"] for p in predicted])
    heights = np.array([p["height"] for p in predicted])
    for i, ref in enumerate(refs):
        a, b = ref["axis"]
        d = centers - ref["origin"]
        align = axes @ [a, b]
        x, y = d @ [a, 0, b], d[:, 1]
        w = widths * np.abs(align)
        l, bottom, r, top = ref["bounds"]
        dx = np.minimum(r, x+w/2) - np.maximum(l, x-w/2)
        dy = np.minimum(top, y+heights/2) - np.maximum(bottom, y-heights/2)
        area = np.maximum(dx, 0) * np.maximum(dy, 0)
        same = (align >= MIN_COS) & (np.abs(d @ [b, 0, -a]) <= MAX_DEPTH)
        result[i, same] = (area / ((r-l)*(top-bottom) + w*heights-area))[same]
    return result


def match(scores):
    # One extra valid pair outweighs the largest possible difference in total IoU.
    allowed = scores >= IOU
    weight = np.where(allowed, scores + min(scores.shape) + 1, 0)
    left, right = linear_sum_assignment(-weight)
    return {int(i): int(j) for i, j in zip(left, right) if allowed[i, j]}


def evaluate(rows, predictions, proxy=False):
    refs = [r for r in rows if proxy or r["status"] == "confirmed"]
    ignored = [r for r in rows if not proxy and r["status"] in ("occluded", "inferred")]
    scores = overlaps(refs, predictions)
    same = np.array([[r["kind"] == p["kind"] for p in predictions] for r in refs], bool).reshape(scores.shape)
    pairs = match(scores * same)
    used = set(pairs.values())
    by_wall = defaultdict(Counter)
    details = []
    for i, ref in enumerate(refs):
        j = pairs.get(i)
        status = "hit" if j is not None else "miss"
        by_wall[ref["wall"]][ref["kind"]+"_"+status] += 1
        details.append(dict(reference=ref["id"], wall=ref["wall"], kind=ref["kind"],
                            prediction=predictions[j]["id"] if j is not None else None,
                            outcome=status, iou=float(scores[i, j]) if j is not None else None))
    excluded = overlaps(ignored, predictions)
    for j, p in enumerate(predictions):
        if j in used:
            continue
        best = int(scores[:, j].argmax()) if refs else None
        outcome = "extra"
        if best is not None and scores[best, j] >= IOU:
            outcome = "duplicate" if same[best, j] else "wrong_kind"
        elif any(r["kind"] == p["kind"] and excluded[i, j] >= IOU for i, r in enumerate(ignored)):
            outcome = "unverified"
        nearest = refs[best] if best is not None and scores[best, j] else None
        wall = nearest["wall"] if nearest else "unassigned"
        by_wall[wall][p["kind"]+"_"+outcome] += 1
        details.append(dict(prediction=p["id"], kind=p["kind"], outcome=outcome, wall=wall,
                            nearest=nearest["id"] if nearest else None,
                            iou=float(scores[best, j]) if nearest else None))
    summary = {}
    for kind in (*KINDS, "all"):
        counts = Counter(d["outcome"] for d in details if kind == "all" or d["kind"] == kind)
        hits = counts["hit"]
        total = hits + counts["miss"]
        detected = sum(counts.values()) - counts["miss"] - counts["unverified"]
        stats = dict(counts=counts, references=total, predictions=detected)
        stats["candidate_overlap" if proxy else "recall"] = hits/total if total else None
        if not proxy:
            stats["precision"] = hits/detected if detected else None
            stats["recall_at_least_90_percent"] = hits*10 >= total*9 if total else None
        summary[kind] = stats
    return dict(mode="candidate_comparison" if proxy else "reviewed_geometry",
                summary=summary, by_wall=by_wall, details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("output", type=Path)
    for op in ("freeze", "compare", "score"):
        cmd = sub.add_parser(op)
        cmd.add_argument("seed", type=Path)
        if op != "compare":
            cmd.add_argument("review", type=Path)
        if op != "freeze":
            cmd.add_argument("obj", type=Path)
            cmd.add_argument("--same-frame", required=True, action="store_true",
                             help="确认已对齐到参考模型的同一米制坐标系")
        cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        return prepare(args.output)
    seed = read(args.seed)
    if args.command == "freeze":
        return freeze(seed, read(args.review), args.output)
    proxy = args.command == "compare"
    data = seed
    if not proxy:
        data = verified(seed, read(args.review))
        if digest(args.obj) == seed["obj_sha256"]:
            raise ValueError("参考模型只能使用 compare 自检，不可作为独立预测评分")
    report = evaluate(data["rows"], panels(args.obj), proxy)
    report.update(obj_sha256=digest(args.obj), reference_sha256=fingerprint(data),
                  dataset=data["dataset"], iou=IOU, max_depth=MAX_DEPTH,
                  max_angle_degrees=10, input_fingerprint=data["inputs"],
                  statuses=Counter(r["status"] for r in data["rows"]))
    save(args.output, report)
    if proxy and seed["tag"] == "factory" and report["obj_sha256"] != seed["obj_sha256"]:
        if args.output.parent.resolve() == args.seed.parent.resolve():
            comparison_page(args.output.with_suffix(".html"), report)
    print(report["mode"], report["summary"])


if __name__ == "__main__":
    main()
