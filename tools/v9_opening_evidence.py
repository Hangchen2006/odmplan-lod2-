"""Make a local, read-only review sheet from a run's rectified views."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image


def panel(root, view):
    path = root / "views" / (view["tile"] + ".jpg")
    if path.resolve().parent != (root / "views").resolve():
        raise ValueError("Invalid evidence path")
    with Image.open(path) as image:
        w, h = image.size
    l, t, r, b = view["box_px"]
    span = max(1.8*(b-t), 2*(r-l), 100)
    x, y = (l+r)/2-span/2, (t+b)/2-span/2
    url = "views/" + quote(path.name)
    detector = ""
    if "detector_px" in view:
        a, u, c, v = view["detector_px"]
        detector = (f'<rect x="{a}" y="{u}" width="{c-a}" height="{v-u}" '
                    'fill="none" stroke="#39def2" stroke-dasharray="4 3"/>')
    return (f'<a href="{url}"><svg viewBox="{x} {y} {span} {span}">'
            f'<image href="{url}" width="{w}" height="{h}"/>'
            f'{detector}'
            f'<rect x="{l}" y="{t}" width="{r-l}" height="{b-t}" '
            'fill="none" stroke="#fc4" vector-effect="non-scaling-stroke"/>'
            f'</svg>{escape(view["image"])}</a>')


def write_sheet(run):
    root = run / "odm_texturing/facade_evidence"
    walls = json.loads((root / "openings.json").read_text(encoding="utf8"))
    lines = ['''<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
    <title>立面证据复核</title><style>
    body{max-width:1050px;margin:3em auto;font:16px/1.6 sans-serif;color:#193644}
    details{padding:1em;border-top:1px solid #bbb}summary{cursor:pointer}
    div{display:flex;overflow:auto;gap:12px}a{font:13px/2 monospace;color:#065c64}
    svg{display:block;width:260px;background:#eee}</style>
    <h1>立面证据复核</h1><p>沿墙距离从该墙起点量起。黄框是照片观测范围，点击可看完整整流图。
    局部窗框只显示可见部分，模型尺寸由同排窗估计。蓝色虚线标出分离前的门检测框。
    可见门高只量到雨棚遮挡处。雨棚黄框标出前沿，厚度为规则化值。所有结果均待复核。</p>''']
    for wall in walls:
        items = sorted(wall["openings"]+wall.get("canopies", []),
                       key=lambda o: (o["bounds"][0], -o["bounds"][1]))
        lines.append(f'<h2>建筑 {wall["building"]} · 墙 {wall["edge"]}</h2>')
        for item in items:
            views = item.get("views", [])
            l, b, r, t = item["bounds"]
            label = {"storey_ray": "同排窗 · 完整框", "paired_jambs": "同排窗 · 局部框",
                     "partial_jambs": "门洞 · 门框下段遮挡 · 门底采用地面标高",
                     "visible_aperture": "门洞 · 可见净高", "repeated_frame": "多视角完整窗框"}.get(
                item.get("method"), "门" if item["kind"] == "door" else "窗")
            if item["kind"] == "canopy":
                state = "门洞已关联" if "door_bounds" in item else "未确认门洞"
                label = f'雨棚 · {state} · 外挑 {item["depth_m"]:.2f} m'
            expand = " open" if label != "窗" else ""
            lines.append(f'<details{expand}><summary>{label}　沿墙 {(l+r)/2:.2f} m　'
                         f'宽 {r-l:.2f} m　离地 {b:.2f} 至 {t:.2f} m　'
                         f'{len(views)} 张</summary><div>')
            lines.extend(panel(root, view) for view in views)
            lines.append("</div>")
            if item.get("row_planes"):
                check = views[-1]
                lines.append(f'<p>第三机位独立复核，前沿竖向残差 {check["residual_px"]:+d} 像素，'
                             f'可见区内亮边支持率 {check["support"]:.0%}。'
                             '尺寸采用前两个机位共同观测到的范围。</p>')
            if item.get("aperture_checks"):
                reasons = {"jamb_occluded": "门框证据不足", "width": "框宽不符",
                           "unclear_head": "上沿不清", "approach_obstructed": "近地通道未通过",
                           "observed": "门框和通道可见"}
                counts = Counter(check["reason"] for check in item["aperture_checks"])
                lines.append("<p>门洞复查　" + "　".join(
                    f'{reasons.get(key, "未确认")} {n} 张' for key, n in counts.items()) + "</p>")
            lines.append("</details>")
    (root / "review.html").write_text("\n".join(lines)+"</html>", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    write_sheet(parser.parse_args().run)
