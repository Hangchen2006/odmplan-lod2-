# -*- coding: utf-8 -*-
"""ODM 风格成果报告（对应 ODM 的 ``odm_report`` 阶段）。

输出：
  ``odm_report/stats.json``   与 ODM stats.json 类似的统计树
  ``odm_report/report.pdf``   A4 质量报告（中文字体用 reportlab 内置宋体）
  ``odm_report/report.html``  可离线打开的图文报告
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

from odmcompat import photo as odm_photo


def _clean(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else float(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def build_stats(payload: dict) -> dict:
    """由流水线汇总数据构造 ODM 风格 stats。"""
    sfm = payload.get("sfm") or {}
    dense = payload.get("dense") or {}
    mesh = payload.get("mesh") or {}
    ortho = payload.get("orthophoto") or {}
    dsm = payload.get("dsm") or {}
    capture = payload.get("capture") or {}
    return {
        "odmplan": {
            "version": payload.get("version", ""),
            "created": payload.get("created"),
            "elapsed_sec": payload.get("elapsed_sec"),
            "source": payload.get("source"),
        },
        "dataset": {
            "images_total": capture.get("total_files"),
            "images_visible": capture.get("visible_count"),
            "images_thermal": capture.get("thermal_count"),
            "images_used": capture.get("selected_count"),
            "width": capture.get("width"),
            "height": capture.get("height"),
            "rtk_images": capture.get("rtk_count"),
            "camera_model": capture.get("camera_model"),
        },
        "sfm": {
            "registered": sfm.get("registered"),
            "total": sfm.get("total"),
            "pairs": sfm.get("pairs"),
            "points3D": sfm.get("points3D"),
            "mean_reprojection_error_px": sfm.get("mean_reprojection_error_px"),
            "focal_px": sfm.get("focal_px"),
            "backend": sfm.get("backend"),
            "elapsed_sec": sfm.get("elapsed_sec"),
            "registration_ratio": sfm.get("registration_ratio"),
        },
        "night": payload.get("night") or {},
        "georeferencing": payload.get("geo") or {},
        "pointcloud": {
            "points_raw": dense.get("points_raw"),
            "points": dense.get("points"),
            "voxel_size_m": dense.get("voxel_size"),
            "gpu": dense.get("gpu"),
            "elapsed_sec": dense.get("elapsed_sec"),
            "bbox": payload.get("bbox"),
        },
        "mesh": {
            "vertices": mesh.get("vertices"),
            "faces": mesh.get("faces"),
            "textured": mesh.get("textured"),
            "texture_px": mesh.get("texture_px"),
            "elapsed_sec": mesh.get("elapsed_sec"),
        },
        "orthophoto": {
            "width": ortho.get("width"),
            "height": ortho.get("height"),
            "resolution_m": ortho.get("resolution_m"),
            "requested_resolution_m": (ortho.get("bounds") or {}).get("requested_resolution_m"),
            "point_spacing_m": (ortho.get("bounds") or {}).get("point_spacing_m"),
            "resolution_capped": (ortho.get("bounds") or {}).get("resolution_capped"),
            "valid_ratio": ortho.get("valid_ratio"),
            "bounds": ortho.get("bounds"),
        },
        "dem": {
            "width": dsm.get("width"),
            "height": dsm.get("height"),
            "resolution_m": dsm.get("resolution_m"),
            "requested_resolution_m": (dsm.get("bounds") or {}).get("requested_resolution_m"),
            "point_spacing_m": (dsm.get("bounds") or {}).get("point_spacing_m"),
            "resolution_capped": (dsm.get("bounds") or {}).get("resolution_capped"),
            "z_min": (dsm.get("bounds") or {}).get("z_min"),
            "z_max": (dsm.get("bounds") or {}).get("z_max"),
        },
        "3dtiles": payload.get("b3dm") or {},
        "refill_suggestions": {
            "count": (payload.get("refill_suggestions") or {}).get("count"),
            "hole_clusters": (payload.get("refill_suggestions") or {}).get("hole_clusters"),
            "suggestions": (payload.get("refill_suggestions") or {}).get("suggestions") or [],
        },
    }


def write_stats(tree, payload: dict) -> Path:
    stats = build_stats(payload)
    tree.odm_report.mkdir(parents=True, exist_ok=True)
    path = tree.odm_report / "stats.json"
    path.write_text(json.dumps(_clean(stats), ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def _fmt(value, digits=2, suffix=""):
    try:
        v = float(value)
        if not math.isfinite(v):
            return "—"
        if digits == 0:
            return f"{v:,.0f}{suffix}"
        return f"{v:,.{digits}f}{suffix}"
    except Exception:
        return "—" if value is None else str(value)


def _table_rows(payload: dict) -> list[tuple[str, str]]:
    cap = payload.get("capture") or {}
    sfm = payload.get("sfm") or {}
    dense = payload.get("dense") or {}
    mesh = payload.get("mesh") or {}
    ortho = payload.get("orthophoto") or {}
    dsm = payload.get("dsm") or {}
    geo = payload.get("geo") or {}
    bbox = payload.get("bbox") or {}
    rows = [
        ("输入影像", f"{cap.get('visible_count', 0)} 张可见光"
                     + (f" + {cap.get('thermal_count')} 张热红外" if cap.get("thermal_count") else "")),
        ("本次使用", f"{cap.get('selected_count', 0)} 张 · {cap.get('width')}×{cap.get('height')}"),
        ("RTK 影像（本次）", f"{cap.get('rtk_count', 0)} 张"),
        ("空三注册", f"{sfm.get('registered', 0)} / {sfm.get('total', 0)} 张"),
        ("有效像对", _fmt(sfm.get("pairs"), 0)),
        ("稀疏点", _fmt(sfm.get("points3D"), 0)),
        ("重投影误差", _fmt(sfm.get("mean_reprojection_error_px"), 3, " px")),
        ("SfM 后端", str(sfm.get("backend", "—"))),
        ("稠密点云", f"{_fmt(dense.get('points'), 0)} 点"
                     + ("（GPU）" if dense.get("gpu") else "（CPU）")),
        ("网格", f"{_fmt(mesh.get('vertices'), 0)} 顶点 / {_fmt(mesh.get('faces'), 0)} 面"
                 + ("（真实影像纹理）" if mesh.get("textured") else "（顶点色）")),
        ("纹理图集", ("{0}×{1} px".format(*mesh["texture_px"])
                      if mesh.get("texture_px") else "—")),
        ("正射影像", f"{ortho.get('width', 0)}×{ortho.get('height', 0)} px · "
                     f"{_fmt(ortho.get('resolution_m', 0) * 100, 1, ' cm/px')}"
                     + ("（受点距限制）" if (ortho.get("bounds") or {}).get("resolution_capped")
                        else "")),
        ("DSM", f"{dsm.get('width', 0)}×{dsm.get('height', 0)} px · "
                f"{_fmt(dsm.get('resolution_m', 0) * 100, 1, ' cm/px')}"
                + ("（受点距限制）" if (dsm.get("bounds") or {}).get("resolution_capped")
                   else "")),
        ("场景范围", f"{_fmt(bbox.get('extent', [0, 0, 0])[0], 1)} × "
                     f"{_fmt(bbox.get('extent', [0, 0, 0])[1], 1)} m"),
        ("高差", _fmt((dsm.get("bounds") or {}).get("z_max", 0)
                       - (dsm.get("bounds") or {}).get("z_min", 0), 1, " m")),
        ("RTK 配准 RMSE", _fmt(geo.get("camera_rmse"), 3, " m")),
        ("总耗时", _fmt((payload.get("elapsed_sec") or 0) / 60.0, 1, " 分钟")),
    ]
    night = payload.get("night") or {}
    if night.get("enabled") or night.get("force_prior"):
        prior = night.get("prior") or {}
        sigma = prior.get("sigma_mean")
        def _on(v):
            return "开" if v else "关"
        rows.extend([
            ("夜间预处理",
             f"增强={_on(night.get('deblur'))} · "
             f"mask={_on(night.get('mask'))} · "
             f"先验={_on(night.get('force_prior'))}"),
            ("夜间增强耗时", _fmt(night.get("enhance_elapsed_sec"), 1, " s")),
            ("mask 保有率", _fmt(float(night.get("mean_mask_keep_ratio") or 0) * 100,
                               1, " %")),
            ("先验 σ（均）", _fmt(sigma, 2, " m") if sigma is not None else "—"),
            ("注册率", _fmt(float(night.get("registration_ratio") or 0) * 100,
                           1, " %")),
        ])
    refill = payload.get("refill_suggestions") or {}
    if int(refill.get("count") or 0) > 0:
        top = (refill.get("suggestions") or [{}])[0].get("message") or "—"
        rows.append(("补飞建议", f"{int(refill['count'])} 条 · {top}"))
    return rows


def _refill_html(payload: dict) -> str:
    refill = payload.get("refill_suggestions") or {}
    tips = list(refill.get("suggestions") or [])
    if not tips:
        return ""
    items = "".join(f"<li>{t.get('message', '')}</li>" for t in tips[:8])
    return (f"<h2>补飞建议</h2><ul>{items}</ul>"
            "<p style='color:#8b98a9;font-size:12px'>"
            "详见 refill_suggestions.json / .geojson</p>")


def write_html(tree, payload: dict) -> Path:
    tree.odm_report.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in _table_rows(payload))
    notes = "".join(f"<li>{n}</li>" for n in (payload.get("notes") or []))
    images = []
    for key, title in (("contact_sheet", "输入影像联系表"),
                       ("texture_atlas", "纹理图集（来自原始影像）"),
                       ("ortho_preview", "正射影像"),
                       ("dsm_preview", "DSM 晕渲")):
        rel = payload.get(key)
        if rel:
            images.append(f"<figure><img src='../{rel}' alt='{title}'>"
                          f"<figcaption>{title}</figcaption></figure>")
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>odmplan 三维重建报告</title>
<style>
 body {{ background:#0e1116; color:#dbe3ee; font:14px/1.7 "Segoe UI", "Microsoft YaHei", sans-serif; margin:0; padding:32px; }}
 h1 {{ font-size:24px; margin:0 0 4px; }} h2 {{ font-size:16px; color:#8fd0ff; margin-top:28px; }}
 .sub {{ color:#8b98a9; margin-bottom:24px; }}
 table {{ border-collapse:collapse; width:min(760px,100%); }}
 th, td {{ border-bottom:1px solid #222a35; padding:6px 10px; text-align:left; }}
 th {{ color:#8b98a9; font-weight:500; width:160px; }}
 figure {{ display:inline-block; margin:0 16px 16px 0; vertical-align:top; }}
 img {{ max-width:760px; width:100%; border-radius:6px; border:1px solid #222a35; }}
 figcaption {{ color:#8b98a9; font-size:12px; margin-top:4px; }}
 ul {{ color:#b9c5d4; }}
</style></head><body>
<h1>odmplan 三维重建质量报告</h1>
<div class="sub">{payload.get('source', '')} · 生成于 {payload.get('created', '')}</div>
<h2>工程摘要</h2><table>{rows}</table>
<h2>成果预览</h2>{''.join(images) or '<p>无预览图</p>'}
{_refill_html(payload)}
<h2>说明</h2><ul>{notes}</ul>
</body></html>"""
    path = tree.odm_report / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


def write_pdf(tree, payload: dict, images: dict | None = None) -> Path | None:
    """A4 质量报告；reportlab 不可用时返回 None。"""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph,
                                        SimpleDocTemplate, Spacer, Table, TableStyle)
    except Exception:
        return None
    font = "Helvetica"
    bold = "Helvetica-Bold"
    # 优先用 Windows 自带的微软雅黑（中英文都好看）；失败再退回 reportlab 内置宋体
    try:
        from reportlab.pdfbase.ttfonts import TTFont
        for path, name in ((r"C:\Windows\Fonts\msyh.ttc", "MSYH"),
                           (r"C:\Windows\Fonts\msyhbd.ttc", "MSYH-Bold")):
            pdfmetrics.registerFont(TTFont(name, path, subfontIndex=0))
        font, bold = "MSYH", "MSYH-Bold"
    except Exception:
        try:
            pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
            font = "STSong-Light"
        except Exception:
            pass
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("cn-title", parent=styles["Title"], fontName=bold,
                                 fontSize=20, leading=26, textColor=colors.HexColor("#1f2d3d"))
    h2 = ParagraphStyle("cn-h2", parent=styles["Heading2"], fontName=bold, fontSize=13,
                        leading=18, spaceBefore=12, spaceAfter=6,
                        textColor=colors.HexColor("#15507a"))
    body = ParagraphStyle("cn-body", parent=styles["BodyText"], fontName=font, fontSize=9.5,
                          leading=15, textColor=colors.HexColor("#333333"))
    small = ParagraphStyle("cn-small", parent=body, fontSize=8, textColor=colors.HexColor("#666666"))

    tree.odm_report.mkdir(parents=True, exist_ok=True)
    path = tree.odm_report / "report.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4,
                            leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm,
                            title="odmplan 三维重建报告", author="odmplan")
    story = [
        Paragraph("odmplan 三维重建质量报告", title_style),
        Paragraph(f"{payload.get('source', '')}<br/>生成时间：{payload.get('created', '')}",
                  small),
        Spacer(1, 8),
    ]
    rows = [("项目", "结果")] + _table_rows(payload)
    data = [[Paragraph(str(a), body), Paragraph(str(b), body)] for a, b in rows]
    table = Table(data, colWidths=[42 * mm, 120 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f5")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#123d5c")),
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b9c8d6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f9fc")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [table, Spacer(1, 10)]
    rl_images = []
    temp_files: list[Path] = []
    for key, title in (("contact_sheet", "输入影像联系表（部分）"),
                       ("texture_atlas", "纹理图集（原始影像投影）"),
                       ("ortho_preview", "正射影像 odm_orthophoto.tif"),
                       ("dsm_preview", "DSM 晕渲 odm_dem/dsm.tif")):
        p = (images or {}).get(key)
        if p and Path(p).exists():
            try:
                from PIL import Image as PILImage
                src = Path(p)
                with PILImage.open(src) as im:
                    w, h = im.size
                # 大纹理图集先缩成 JPEG，避免 PDF 被几十 MB 的 PNG 撑大
                if w > 1800 or h > 1800 or src.stat().st_size > 4 * 1024 * 1024:
                    tmp = tree.odm_report / f"_preview_{key}.jpg"
                    with PILImage.open(src) as im:
                        im = im.convert("RGB")
                        im.thumbnail((1800, 1800), PILImage.Resampling.LANCZOS)
                        im.save(tmp, quality=86)
                    temp_files.append(tmp)
                    src = tmp
                    with PILImage.open(src) as im:
                        w, h = im.size
                max_w = 170 * mm
                max_h = 95 * mm
                scale = min(max_w / w, max_h / h)
                rl_images.append(RLImage(str(src), width=w * scale, height=h * scale))
                rl_images.append(Paragraph(title, small))
                rl_images.append(Spacer(1, 6))
            except Exception:
                continue
    if rl_images:
        story.append(PageBreak())
        story.append(Paragraph("成果预览", h2))
        story += rl_images
    story.append(PageBreak())
    refill = payload.get("refill_suggestions") or {}
    tips = list(refill.get("suggestions") or [])
    if tips:
        story.append(Paragraph("补飞建议", h2))
        for tip in tips[:8]:
            story.append(Paragraph(f"• {tip.get('message', '')}", body))
        story.append(Paragraph(
            "详见 odm_report/refill_suggestions.json 与 .geojson。", small))
        story.append(Spacer(1, 8))
    story.append(Paragraph("参数与说明", h2))
    opts = payload.get("options_summary") or ""
    if opts:
        story.append(Paragraph(f"ODM 参数：{opts}", body))
    for note in payload.get("notes") or []:
        story.append(Paragraph(f"• {note}", body))
    story.append(Spacer(1, 8))
    story.append(Paragraph("完整参数见 options.json / stats.json。", small))
    try:
        doc.build(story)
        return path
    except Exception:
        try:
            path.unlink()
        except Exception:
            pass
        return None
    finally:
        for tmp in temp_files:
            try:
                tmp.unlink()
            except Exception:
                pass
