"""Professional PDF report generation with ReportLab (no external services)."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)

from config import APP_NAME, APP_SUBTITLE, APP_VERSION, DISCLAIMER

INK = colors.HexColor("#1F2937")
MUTED = colors.HexColor("#5B6B73")
TEAL = colors.HexColor("#0F4C5C")
ACCENT = colors.HexColor("#2A9D8F")
MINT = colors.HexColor("#E8F4F2")
LINE = colors.HexColor("#D6E4E2")
AMBER = colors.HexColor("#B45309")
RED = colors.HexColor("#B91C1C")
GREEN = colors.HexColor("#15803D")

STATUS_COLOR = {
    "corroborated": GREEN,
    "image_only": TEAL,
    "note_only": ACCENT,
    "discordant": RED,
}

STATUS_TEXT = {
    "ok": "Complete",
    "review_required": "Review required",
    "no_positive_findings": "No positive findings",
    "no_evidence": "No usable evidence",
}


def _esc(value) -> str:
    return escape("" if value is None else str(value))


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold",
                                fontSize=20, leading=24, textColor=TEAL, alignment=TA_LEFT,
                                spaceAfter=2),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontName="Helvetica",
                                   fontSize=9.5, leading=13, textColor=MUTED),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold",
                             fontSize=13, leading=16, textColor=TEAL, spaceBefore=14, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold",
                             fontSize=10.5, leading=14, textColor=INK, spaceBefore=8, spaceAfter=3),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica",
                               fontSize=9, leading=13, textColor=INK, spaceAfter=3),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontName="Helvetica",
                                fontSize=7.8, leading=10.5, textColor=MUTED),
        "cell": ParagraphStyle("cell", parent=base["BodyText"], fontName="Helvetica",
                               fontSize=8, leading=10.5, textColor=INK),
        "cell_bold": ParagraphStyle("cell_bold", parent=base["BodyText"], fontName="Helvetica-Bold",
                                    fontSize=8, leading=10.5, textColor=INK),
        "th": ParagraphStyle("th", parent=base["BodyText"], fontName="Helvetica-Bold",
                             fontSize=7.8, leading=10, textColor=colors.white),
        "badge": ParagraphStyle("badge", parent=base["BodyText"], fontName="Helvetica-Bold",
                                fontSize=8, leading=10, textColor=colors.white),
    }


def _footer(canvas, doc):
    canvas.saveState()
    width, _ = A4
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 16 * mm, width - 18 * mm, 16 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 11 * mm, f"{APP_NAME} — {APP_SUBTITLE} · AI-assisted summary, not a diagnosis")
    canvas.drawRightString(width - 18 * mm, 11 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _badge(text: str, color) -> Table:
    t = Table([[Paragraph(_esc(text), _styles()["badge"])]], colWidths=[74 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def _table(header, rows, widths, style):
    data = [[Paragraph(_esc(h), style["th"]) for h in header]]
    for row in rows:
        data.append([c if hasattr(c, "wrap") else Paragraph(_esc(c), style["cell"]) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FBFA")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def build_pdf(report: dict) -> bytes:
    style = _styles()
    buf = io.BytesIO()
    doc = BaseDocTemplate(
        buf, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=22 * mm,
        title=f"Dental AI Report — {report.get('meta', {}).get('patient_ref', '')}",
        author=f"{APP_NAME} {APP_VERSION}",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="report", frames=[frame], onPage=_footer)])

    meta = report.get("meta", {})
    story = []
    story.append(Paragraph(f"{APP_NAME.upper()} · CLINICAL AI SUMMARY", style["subtitle"]))
    story.append(Paragraph("Multimodal Dental AI Report", style["title"]))
    story.append(Paragraph(
        f"{APP_SUBTITLE} · Version {APP_VERSION} · Generated {_esc(meta.get('created_utc'))}",
        style["subtitle"],
    ))
    story.append(Spacer(1, 4 * mm))
    story.append(HRFlowable(width="100%", thickness=1.2, color=ACCENT, spaceAfter=4 * mm))

    header_rows = [
        ["Patient reference", meta.get("patient_ref", "Not provided"), "Analysis ID", meta.get("analysis_id", "—")],
        ["System status", STATUS_TEXT.get(meta.get("status"), meta.get("status", "—")), "Report type", meta.get("report_type", "—")],
    ]
    ht = Table(
        [[Paragraph(_esc(a), style["cell_bold"]), Paragraph(_esc(b), style["cell"]),
          Paragraph(_esc(c), style["cell_bold"]), Paragraph(_esc(d), style["cell"])] for a, b, c, d in header_rows],
        colWidths=[30 * mm, 62 * mm, 26 * mm, doc.width - 118 * mm],
    )
    ht.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), MINT),
        ("BOX", (0, 0), (-1, -1), 0.5, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(ht)
    story.append(Spacer(1, 4 * mm))

    inp = report.get("input_summary", {})
    sec = iter(range(1, 20))
    story.append(Paragraph(f"{next(sec)}. Input summary", style["h1"]))
    story.append(Paragraph(
        f"Images supplied: <b>{inp.get('n_images', 0)}</b> · CV unit: <b>{_esc(inp.get('cv_unit') or 'not run')}</b> · "
        f"Clinical note: <b>{inp.get('note_chars', 0)} characters</b> · NLP input mode: "
        f"<b>{_esc(inp.get('nlp_input_mode') or 'not run')}</b>",
        style["body"],
    ))
    if inp.get("images"):
        rows = []
        for im in inp["images"]:
            rows.append([
                (int(im.get("index", 0)) + 1), im.get("format", "—"),
                f"{im.get('width', '—')} × {im.get('height', '—')}",
                (im.get("sha256") or "—")[:16] + "…",
            ])
        story.append(_table(["#", "Format", "Pixels", "SHA-256 (prefix)"], rows,
                            [10 * mm, 20 * mm, 32 * mm, doc.width - 62 * mm], style))

    story.append(Paragraph(f"{next(sec)}. Visual findings — image model", style["h1"]))
    if report.get("visual_findings"):
        rows = []
        for f in report["visual_findings"]:
            rows.append([
                f.get("label"),
                f"{f['score']:.3f}" if f.get("score") is not None else "—",
                f"{f['threshold']:.3f}" if f.get("threshold") is not None else "—",
                f.get("reliability", "—"),
                f"{f['test_auroc']:.3f}" if f.get("test_auroc") is not None else "—",
            ])
        story.append(_table(["Finding", "Model score", "Threshold", "Reliability", "Test AUROC"], rows,
                            [58 * mm, 25 * mm, 24 * mm, 32 * mm, doc.width - 139 * mm], style))
    else:
        story.append(Paragraph("No visual finding crossed its decision threshold, or no usable image was supplied.",
                               style["body"]))

    story.append(Paragraph(f"{next(sec)}. Clinical findings — BiomedBERT", style["h1"]))
    if report.get("clinical_findings"):
        rows = []
        for f in report["clinical_findings"]:
            rows.append([
                f.get("label"),
                f"{f['score']:.3f}" if f.get("score") is not None else "—",
                f"{f['threshold']:.3f}" if f.get("threshold") is not None else "—",
                f.get("reliability", "—"),
                f"{f['test_f1']:.3f}" if f.get("test_f1") is not None else "—",
            ])
        story.append(_table(["Finding", "Model score", "Threshold", "Reliability", "Test F1"], rows,
                            [58 * mm, 25 * mm, 24 * mm, 32 * mm, doc.width - 139 * mm], style))
    else:
        story.append(Paragraph("No clinical label crossed its threshold, or no note was supplied.", style["body"]))

    story.append(Paragraph(f"{next(sec)}. Symptoms, teeth and supporting rules", style["h1"]))
    symptoms = report.get("symptoms", [])
    teeth = report.get("tooth_numbers", [])
    mentions = report.get("rule_based_support", {}).get("label_mentions", [])
    story.append(Paragraph(
        "<b>Symptoms:</b> " + (", ".join(_esc(s.get("symptom")) for s in symptoms) if symptoms else "none extracted"),
        style["body"]))
    story.append(Paragraph(
        "<b>Tooth numbers (FDI):</b> " + (", ".join(str(t.get("tooth")) for t in teeth) if teeth else "none extracted"),
        style["body"]))
    story.append(Paragraph(
        "<b>Keyword mentions:</b> " + (", ".join(_esc(m.get("label_display")) for m in mentions) if mentions else "none"),
        style["body"]))
    story.append(Paragraph(
        "Rule-based extraction is a supporting feature. It is not a model prediction and can be incomplete or wrong.",
        style["small"]))

    story.append(Paragraph(f"{next(sec)}. Integrated multimodal findings", style["h1"]))
    if report.get("integrated_findings"):
        for f in report["integrated_findings"]:
            story.append(Paragraph(_esc(f.get("finding")), style["h2"]))
            story.append(_badge(f.get("status_label", ""), STATUS_COLOR.get(f.get("status"), MUTED)))
            story.append(Spacer(1, 1.5 * mm))
            story.append(Paragraph(_esc(f.get("explanation")), style["body"]))
            story.append(Paragraph(
                f"<i>Mapping:</i> {_esc(f.get('mapping_rationale'))}", style["small"]))
            story.append(Spacer(1, 1.5 * mm))
    else:
        story.append(Paragraph("No integrated findings were produced.", style["body"]))

    story.append(Paragraph(f"{next(sec)}. Fusion method and evidence policy", style["h1"]))
    for item in report.get("fusion", {}).get("explanation", []):
        story.append(Paragraph("• " + _esc(item), style["body"]))
    story.append(Paragraph(
        f"<b>Method:</b> {_esc(report.get('fusion', {}).get('method'))}", style["body"]))
    story.append(Paragraph(
        f"<b>Confidence policy:</b> {_esc(report.get('fusion', {}).get('confidence_policy'))}", style["body"]))

    conflicts = report.get("fusion", {}).get("conflicts", [])
    if conflicts:
        story.append(Paragraph(f"{next(sec)}. Discordance / conflicts", style["h1"]))
        for c in conflicts:
            story.append(Paragraph("• " + _esc(c.get("message")), style["body"]))

    story.append(Paragraph(f"{next(sec)}. Confidence information", style["h1"]))
    conf = report.get("confidence_information", {})
    story.append(Paragraph(f"<b>CV scores:</b> {_esc(conf.get('cv_scores'))}", style["body"]))
    story.append(Paragraph(f"<b>NLP scores:</b> {_esc(conf.get('nlp_scores'))}", style["body"]))
    story.append(Paragraph("<b>Combined multimodal score:</b> not calculated (no paired validation data).",
                           style["body"]))

    story.append(Paragraph(f"{next(sec)}. Limitations", style["h1"]))
    for item in report.get("limitations", []):
        story.append(Paragraph("• " + _esc(item), style["body"]))

    story.append(Spacer(1, 5 * mm))
    disc = Table([[Paragraph("<b>Important</b><br/>" + _esc(DISCLAIMER), style["small"])]],
                 colWidths=[doc.width])
    disc.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF7ED")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#F59E0B")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(disc)

    doc.build(story)
    return buf.getvalue()
