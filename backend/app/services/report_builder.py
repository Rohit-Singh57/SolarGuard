"""Builds the downloadable files of an inspection: PDF, CSV, JSON and ZIP.

PDF sections (blueprint 16.1): cover, summary with charts, farm map, maintenance priority
table, a detail block for every panel that is not healthy, changes since the previous
inspection, methodology and disclaimer. ReportLab for the layout, Matplotlib for the charts.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,  # noqa: E402
                                Table, TableStyle)

from app.config import settings  # noqa: E402
from app.models import Inspection, Panel  # noqa: E402

LABEL = {"normal": "Normal", "soiled": "Soiled / Dust", "physical_damage": "Physical Damage",
         "hotspot": "Hotspot / Electrical Fault", "shading": "Shading / Obstruction", "unknown": "UNKNOWN"}
LEVEL_HEX = {"healthy": "#4CAF50", "low": "#FFEB3B", "medium": "#FF9800", "high": "#F44336",
             "critical": "#821EA0", "unknown": "#9E9E9E"}
CLASS_HEX = {"normal": "#4CAF50", "soiled": "#C8A165", "physical_damage": "#795548", "hotspot": "#F44336", "shading": "#607D8B", "unknown": "#9E9E9E"}
LEVELS = ["healthy", "low", "medium", "high", "critical", "unknown"]
MAX_DETAIL_PANELS = 60
DISCLAIMER = ("This report was produced by an AI system and is a decision aid, not a certified inspection. "
              "Verify every reported fault on site before acting. Severity is an estimate; thermal severity uses "
              "image contrast, not measured temperature. UNKNOWN means the system could not classify the panel "
              "reliably and it needs a manual inspection.")


def _ordered(insp: Inspection) -> list[Panel]:
    return sorted(insp.panels, key=lambda p: (p.grid_row, p.grid_col))


def _ranked(insp: Inspection) -> list[Panel]:
    return sorted((p for p in insp.panels if p.priority_score > 0), key=lambda p: (-p.priority_score, p.panel_code))


def panel_dict(p: Panel) -> dict:
    extra = p.probabilities_json or {}
    return {"panel_code": p.panel_code, "grid_row": p.grid_row, "grid_col": p.grid_col,
            "predicted_class": p.predicted_class.value, "confidence": p.confidence, "is_unknown": p.is_unknown,
            "unknown_reason": extra.get("_unknown_reason"), "model_class": extra.get("_model_class"),
            "probabilities": {k: v for k, v in extra.items() if not k.startswith("_")},
            "severity_score": p.severity_score, "severity_level": p.severity_level.value,
            "affected_area": p.affected_area, "affected_cells": p.affected_cells_json or [],
            "delta_t": p.delta_t, "thermal_contrast": extra.get("_thermal_contrast"),
            "fusion_alpha_rgb": p.fusion_alpha_rgb, "fusion_alpha_thermal": p.fusion_alpha_thermal,
            "priority_score": p.priority_score, "trend": p.trend.value if p.trend else None,
            "recommendation": p.recommendation, "task_status": p.task.status.value if p.task else None,
            "quad": (p.bbox_rgb_json or p.bbox_thermal_json or {}).get("quad")}


# ------------------------------------------------------------------ CSV / JSON
def build_csv(insp: Inspection) -> bytes:
    out = io.StringIO()
    wr = csv.writer(out)
    wr.writerow(["panel", "row", "col", "class", "confidence", "unknown", "severity_score", "severity_level",
                 "priority", "trend", "affected_area_pct", "affected_cells", "action", "task_status"])
    for p in _ordered(insp):
        wr.writerow([p.panel_code, p.grid_row, p.grid_col, p.predicted_class.value, round(p.confidence, 4), p.is_unknown,
                     p.severity_score, p.severity_level.value, p.priority_score, p.trend.value if p.trend else "",
                     round(100 * (p.affected_area or 0), 1), " ".join(p.affected_cells_json or []),
                     p.recommendation or "", p.task.status.value if p.task else ""])
    return out.getvalue().encode("utf-8-sig")          # BOM so that Excel reads UTF-8


def build_json(insp: Inspection) -> bytes:
    data = {"report": "SOLARGUARD inspection", "generated_at": datetime.now(timezone.utc).isoformat(),
            "inspection": {"id": insp.id, "farm": insp.farm.name, "mode": insp.mode.value,
                           "captured_at": insp.captured_at.isoformat() if insp.captured_at else None,
                           "created_at": insp.created_at.isoformat(), "model_version": insp.model_version,
                           "total_panels": insp.total_panels, "healthy_count": insp.healthy_count,
                           "health_score": insp.health_score},
            "class_counts": dict(Counter(p.predicted_class.value for p in insp.panels)),
            "level_counts": dict(Counter(p.severity_level.value for p in insp.panels)),
            "priority_order": [p.panel_code for p in _ranked(insp)],
            "manual_inspection": [p.panel_code for p in _ordered(insp) if p.is_unknown],
            "panels": [panel_dict(p) for p in _ordered(insp)], "disclaimer": DISCLAIMER}
    return json.dumps(data, indent=2).encode("utf-8")


# ------------------------------------------------------------------ PDF
def _fit(path: Path, max_w: float, max_h: float) -> Image | None:
    if not path.is_file():
        return None
    with PILImage.open(path) as im:
        w, h = im.size
    k = min(max_w / w, max_h / h)
    return Image(str(path), width=w * k, height=h * k)


def _charts(insp: Inspection) -> io.BytesIO:
    classes = Counter(p.predicted_class.value for p in insp.panels)
    levels = Counter(p.severity_level.value for p in insp.panels)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    names = [c for c in LABEL if classes.get(c)]
    a.pie([classes[c] for c in names], labels=[LABEL[c] for c in names], autopct="%1.0f%%", textprops={"fontsize": 8},
          colors=[CLASS_HEX[c] for c in names])
    a.set_title("Panels per class", fontsize=10)
    b.bar([l.capitalize() for l in LEVELS], [levels.get(l, 0) for l in LEVELS], color=[LEVEL_HEX[l] for l in LEVELS])
    b.set_title("Panels per severity level", fontsize=10)
    b.tick_params(labelsize=8)
    for i, l in enumerate(LEVELS):
        b.text(i, levels.get(l, 0), str(levels.get(l, 0)), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def _table(rows: list[list], widths: list[float], header_bg: str = "#1F3A5F") -> Table:
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F5F8")])]))
    return t


def build_pdf(insp: Inspection, comparison: dict | None, inspector: str) -> bytes:
    st = getSampleStyleSheet()
    h1, h2, body = st["Heading1"], st["Heading2"], st["BodyText"]
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=9.5)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.6 * cm, title=f"SOLARGUARD inspection {insp.id}", author="SOLARGUARD")
    W = A4[0] - 3.6 * cm
    panels, ranked = _ordered(insp), _ranked(insp)
    date = (insp.captured_at or insp.created_at).strftime("%d %b %Y")
    story: list = []

    # 1. cover
    story += [Spacer(1, 5 * cm), Paragraph("SOLARGUARD", ParagraphStyle("t", parent=h1, fontSize=34, leading=40)),
              Paragraph("Solar farm health inspection report", h2), Spacer(1, 1.2 * cm),
              _table([["Farm", insp.farm.name], ["Location", insp.farm.location or "-"], ["Inspection date", date],
                      ["Mode", {"rgb": "RGB only", "thermal": "Thermal only", "fusion": "RGB + thermal fusion"}[insp.mode.value]],
                      ["Inspector", inspector], ["Report ID", f"SG-{insp.id:05d}"],
                      ["Generated", datetime.now().strftime("%d %b %Y %H:%M")]], [4.5 * cm, W - 4.5 * cm], "#FFFFFF"),
              PageBreak()]
    story[-2].setStyle(TableStyle([("TEXTCOLOR", (0, 0), (-1, 0), colors.black), ("FONTSIZE", (0, 0), (-1, -1), 10),
                                   ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold")]))

    # 2. summary
    classes = Counter(p.predicted_class.value for p in panels)
    story += [Paragraph("1. Executive summary", h1),
              Paragraph(f"<b>Health score: {insp.health_score:.1f}%</b> ({insp.healthy_count} of {insp.total_panels} "
                        f"panels classed as normal). Panels needing manual inspection (UNKNOWN): {classes.get('unknown', 0)}.", body),
              Spacer(1, 0.3 * cm), Image(_charts(insp), width=W, height=W * 3.4 / 9), Spacer(1, 0.3 * cm)]
    if ranked:
        rows = [["Rank", "Panel", "Class", "Severity", "Priority", "Action"]]
        rows += [[n, p.panel_code, LABEL[p.predicted_class.value], f"{p.severity_score:.0f} ({p.severity_level.value})",
                  f"{p.priority_score:.0f}", Paragraph(p.recommendation or "", cell)] for n, p in enumerate(ranked[:5], 1)]
        story += [Paragraph("Top priority panels", h2), _table(rows, [1.2 * cm, 1.6 * cm, 4.2 * cm, 2.8 * cm, 1.6 * cm, W - 11.4 * cm])]
    else:
        story.append(Paragraph("No faulty panels were found in this inspection.", body))
    story.append(PageBreak())

    # 3. farm map
    story.append(Paragraph("2. Farm map", h1))
    for im in insp.images:
        pic = _fit(settings.storage_dir / im.annotated_path, W, 9.5 * cm) if im.annotated_path else None
        if pic:
            story += [Paragraph(f"{im.modality.value.upper()} image", small), pic, Spacer(1, 0.2 * cm)]
    legend = Table([[Paragraph(f'<font color="{LEVEL_HEX[l]}">&#9632;</font> {l.capitalize()}', small) for l in LEVELS]])
    story += [legend, PageBreak()]

    # 4. priority table
    story.append(Paragraph("3. Maintenance priority list", h1))
    if ranked:
        rows = [["Rank", "Panel", "Row, col", "Class", "Sev.", "Prio.", "Trend", "Action"]]
        rows += [[n, p.panel_code, f"{p.grid_row}, {p.grid_col}", LABEL[p.predicted_class.value], f"{p.severity_score:.0f}",
                  f"{p.priority_score:.0f}", p.trend.value if p.trend else "-", Paragraph(p.recommendation or "", cell)]
                 for n, p in enumerate(ranked, 1)]
        story.append(_table(rows, [1.1 * cm, 1.4 * cm, 1.6 * cm, 3.9 * cm, 1.1 * cm, 1.1 * cm, 1.3 * cm, W - 11.5 * cm]))
    else:
        story.append(Paragraph("No maintenance actions.", body))
    unknown = [p.panel_code for p in panels if p.is_unknown]
    if unknown:
        story += [Spacer(1, 0.3 * cm), Paragraph("Manual inspection required", h2), Paragraph(", ".join(unknown), body)]
    story.append(PageBreak())

    # 5. panel details
    detail = ranked + [p for p in panels if p.is_unknown]
    story.append(Paragraph("4. Panel details", h1))
    if not detail:
        story.append(Paragraph("All panels are healthy.", body))
    if len(detail) > MAX_DETAIL_PANELS:
        story.append(Paragraph(f"Showing the first {MAX_DETAIL_PANELS} of {len(detail)} panels; the CSV lists all.", small))
    for p in detail[:MAX_DETAIL_PANELS]:
        extra = p.probabilities_json or {}
        pics = []
        for rel in (p.crop_rgb_path, p.gradcam_rgb_path, p.crop_thermal_path, p.gradcam_thermal_path, extra.get("_cells_path")):
            pic = _fit(settings.storage_dir / rel, 3.1 * cm, 3.1 * cm) if rel else None
            if pic:
                pics.append(pic)
        facts = [f"<b>{p.panel_code}</b> (row {p.grid_row}, col {p.grid_col}) - <b>{LABEL[p.predicted_class.value]}</b>",
                 f"Confidence {p.confidence:.0%}" + (f"; model guess: {LABEL.get(extra.get('_model_class'), '-')}"
                                                     f" ({extra.get('_unknown_reason') or 'flagged'})" if p.is_unknown else ""),
                 f"Severity {p.severity_score:.0f} ({p.severity_level.value}); priority {p.priority_score:.0f}"]
        if p.affected_cells_json:
            facts.append(f"Affected area {100 * (p.affected_area or 0):.0f}%; cells: {', '.join(p.affected_cells_json[:14])}"
                         + (" ..." if len(p.affected_cells_json) > 14 else ""))
        if extra.get("_thermal_contrast") is not None:
            facts.append(f"Thermal contrast {extra['_thermal_contrast']:.0f} gray levels (not a temperature)")
        if p.fusion_alpha_thermal is not None:
            facts.append(f"Model relied {p.fusion_alpha_rgb:.0%} on RGB, {p.fusion_alpha_thermal:.0%} on thermal")
        facts.append(f"Action: {p.recommendation}")
        block = [Paragraph("<br/>".join(facts), small)]
        if pics:
            block.append(Table([pics], hAlign="LEFT"))
        story.append(KeepTogether(block + [Spacer(1, 0.35 * cm)]))
    story.append(PageBreak())

    # 6. comparison
    n = 5
    if comparison:
        c = comparison["counts"]
        story += [Paragraph("5. Changes since the previous inspection", h1),
                  Paragraph(f"Compared with inspection SG-{comparison['a']:05d}: {c['new_fault']} new faults, "
                            f"{c['worsened']} worsened, {c['improved']} improved, {c['resolved']} resolved, "
                            f"{c['unchanged']} unchanged ({comparison['matched_panels']} panels matched by grid position).", body)]
        if comparison["warning"]:
            story.append(Paragraph(f"<b>{comparison['warning']}</b>", body))
        if comparison["changes"]:
            rows = [["Panel", "Change", "Before", "After"]]
            rows += [[r["after"]["panel_code"], r["change"].replace("_", " "),
                      f"{LABEL[r['before']['predicted_class']]} ({r['before']['severity_score']:.0f})",
                      f"{LABEL[r['after']['predicted_class']]} ({r['after']['severity_score']:.0f})"] for r in comparison["changes"][:80]]
            story += [Spacer(1, 0.2 * cm), _table(rows, [2 * cm, 3 * cm, (W - 5 * cm) / 2, (W - 5 * cm) / 2])]
        story.append(Spacer(1, 0.6 * cm))
        n = 6

    # 7. methodology
    story += [Paragraph(f"{n}. Method and disclaimer", h1),
              Paragraph(f"Model version: {insp.model_version or '-'}. Panels are located in the image, each panel is "
                        "classified into one of five health classes, and a panel is reported as UNKNOWN when the "
                        "model's confidence is low or the panel looks unlike its training data. Grad-CAM heatmaps show "
                        "which part of the panel the model used; the cell grid localises that area. Severity = class "
                        "weight combined with affected area (and thermal contrast in thermal and fusion modes). "
                        "Priority adds bonuses for faults that persist, worsen or spread to neighbouring panels.", body),
              Spacer(1, 0.3 * cm), Paragraph(DISCLAIMER, body)]

    def footer(canvas, d):
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.grey)
        canvas.drawString(1.8 * cm, 1 * cm, f"SOLARGUARD - {insp.farm.name} - SG-{insp.id:05d}")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1 * cm, f"Page {d.page}")

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def build_zip(insp: Inspection, pdf: bytes, csv_bytes: bytes, json_bytes: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("report.pdf", pdf)
        z.writestr("panels.csv", csv_bytes)
        z.writestr("result.json", json_bytes)
        for im in insp.images:
            if im.annotated_path and (settings.storage_dir / im.annotated_path).is_file():
                z.write(settings.storage_dir / im.annotated_path, f"annotated_{im.modality.value}.jpg")
        for p in insp.panels:
            for rel in (p.gradcam_rgb_path, p.gradcam_thermal_path):
                if rel and (settings.storage_dir / rel).is_file():
                    z.write(settings.storage_dir / rel, f"heatmaps/{Path(rel).name}")
    return buf.getvalue()
