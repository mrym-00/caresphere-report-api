from __future__ import annotations

from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#102A43")
TEAL = colors.HexColor("#0F8F87")
INK = colors.HexColor("#334E68")
MUTED = colors.HexColor("#6B7C8F")
LINE = colors.HexColor("#DCE5EC")
SOFT = colors.HexColor("#F3F7FA")
RED = colors.HexColor("#B4232C")
GREEN = colors.HexColor("#08795B")
AMBER = colors.HexColor("#9A6100")


def _plain(value: Any, fallback: str = "Not available") -> str:
    if value in (None, "", [], {}):
        return fallback
    text = str(value)
    replacements = {"—": "-", "–": "-", " ": " ", "✓": "Normal"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return escape(text)


def _status_color(status: Any):
    value = str(status or "UNKNOWN").upper()
    if value == "NORMAL":
        return GREEN
    if value in {"ABNORMAL", "LOW", "HIGH"}:
        return RED
    return AMBER


def build_analysis_pdf(analysis: dict) -> bytes:
    """Create a clean downloadable PDF from verified structured analysis."""
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=17 * mm,
        bottomMargin=18 * mm,
        title="Medical Report Analysis",
        author="Medical Report Analyzer",
    )
    base = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY, alignment=TA_LEFT, spaceAfter=4)
    subtitle = ParagraphStyle("Subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=8.5, leading=11, textColor=MUTED)
    section = ParagraphStyle("Section", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=NAVY, spaceBefore=12, spaceAfter=7)
    body = ParagraphStyle("Body", parent=base["BodyText"], fontName="Helvetica", fontSize=9, leading=13, textColor=INK)
    small = ParagraphStyle("Small", parent=body, fontSize=7.5, leading=10, textColor=MUTED)
    table_head = ParagraphStyle("TableHead", parent=small, fontName="Helvetica-Bold", textColor=colors.white, alignment=TA_LEFT)
    table_cell = ParagraphStyle("TableCell", parent=small, fontSize=7.3, leading=9.4, textColor=INK)
    table_strong = ParagraphStyle("TableStrong", parent=table_cell, fontName="Helvetica-Bold", textColor=NAVY)

    story = [
        Paragraph("MEDICAL REPORT ANALYZER", subtitle),
        Paragraph("Medical Report Analysis", title),
        Paragraph("AI-assisted structured review of the uploaded document", subtitle),
        Spacer(1, 8),
    ]

    status = str(analysis.get("overall_status") or "UNKNOWN").replace("_", " ")
    overview = Table(
        [[
            Paragraph(f"<b>Report type</b><br/>{_plain(analysis.get('document_type'))}", body),
            Paragraph(f"<b>Content type</b><br/>{_plain(str(analysis.get('content_mode', 'unknown')).title())}", body),
            Paragraph(f"<b>Overall status</b><br/><font color='{_status_color(status).hexval()}'><b>{_plain(status)}</b></font>", body),
        ]],
        colWidths=[60 * mm, 50 * mm, 50 * mm],
    )
    overview.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT),
        ("BOX", (0, 0), (-1, -1), .6, LINE),
        ("INNERGRID", (0, 0), (-1, -1), .4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([overview, Spacer(1, 6)])

    patient = analysis.get("patient_info") or {}
    if patient:
        story.append(Paragraph("Patient information", section))
        patient_rows = []
        items = list(patient.items())
        for index in range(0, len(items), 2):
            row = []
            for key, value in items[index:index + 2]:
                row.append(Paragraph(f"<b>{_plain(key.replace('_', ' ').title())}</b><br/>{_plain(value)}", body))
            while len(row) < 2:
                row.append("")
            patient_rows.append(row)
        patient_table = Table(patient_rows, colWidths=[80 * mm, 80 * mm])
        patient_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ("BOX", (0, 0), (-1, -1), .5, LINE),
            ("INNERGRID", (0, 0), (-1, -1), .35, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(patient_table)

    results = analysis.get("results") or []
    if results:
        story.append(Paragraph("Test results", section))
        rows = [[
            Paragraph("TEST", table_head), Paragraph("VALUE", table_head), Paragraph("UNIT", table_head),
            Paragraph("REFERENCE RANGE", table_head), Paragraph("STATUS", table_head),
        ]]
        for result in results:
            phase_ranges = result.get("reference_ranges") or []
            if phase_ranges:
                ranges = "<br/>".join(
                    f"<b>{_plain(item.get('label'))}:</b> {_plain(item.get('range'))}"
                    for item in phase_ranges
                )
            else:
                ranges = _plain(result.get("reference_range"), "-")
            result_status = str(result.get("status") or "UNKNOWN").replace("_", " ")
            rows.append([
                Paragraph(_plain(result.get("test")), table_strong),
                Paragraph(_plain(result.get("value")), table_strong),
                Paragraph(_plain(result.get("unit"), "-"), table_cell),
                Paragraph(ranges, table_cell),
                Paragraph(f"<font color='{_status_color(result_status).hexval()}'><b>{_plain(result_status)}</b></font>", table_cell),
            ])
        result_table = Table(rows, colWidths=[34 * mm, 20 * mm, 24 * mm, 62 * mm, 25 * mm], repeatRows=1)
        result_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("BOX", (0, 0), (-1, -1), .5, LINE),
            ("INNERGRID", (0, 0), (-1, -1), .3, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
        ]))
        story.append(result_table)

    findings = analysis.get("findings") or []
    if findings:
        story.append(Paragraph("Clinical findings", section))
        for finding in findings:
            if isinstance(finding, dict):
                finding_status = str(finding.get("status") or "UNKNOWN").replace("_", " ")
                text = (
                    f"<b>{_plain(finding.get('area'), 'Finding')}</b> "
                    f"<font color='{_status_color(finding_status).hexval()}'><b>{_plain(finding_status)}</b></font><br/>"
                    f"{_plain(finding.get('observation'))}"
                )
                if finding.get("explanation"):
                    text += f"<br/><font color='{MUTED.hexval()}'>{_plain(finding['explanation'])}</font>"
            else:
                text = _plain(finding)
            finding_box = Table([[Paragraph(text, body)]], colWidths=[160 * mm])
            finding_box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), SOFT),
                ("BOX", (0, 0), (-1, -1), .5, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]))
            story.extend([finding_box, Spacer(1, 5)])

    story.extend([
        Paragraph("Summary", section),
        Table([[Paragraph(_plain(analysis.get("summary"), "No summary was generated."), body)]], colWidths=[160 * mm], style=[
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EAF6F5")),
            ("BOX", (0, 0), (-1, -1), .6, colors.HexColor("#B9DEDA")),
            ("PADDING", (0, 0), (-1, -1), 9),
        ]),
    ])

    recommendations = analysis.get("recommendations") or []
    if recommendations:
        story.append(Paragraph("Recommendations", section))
        for item in recommendations:
            text = item if not isinstance(item, dict) else "; ".join(f"{key.replace('_', ' ').title()}: {value}" for key, value in item.items() if value not in (None, "", [], {}))
            story.append(Paragraph(f"• {_plain(text)}", body))
            story.append(Spacer(1, 2))

    story.extend([
        Spacer(1, 12),
        Paragraph(_plain(analysis.get("disclaimer"), "This automated analysis is informational and is not a medical diagnosis."), ParagraphStyle(
            "Disclaimer", parent=small, alignment=TA_CENTER, textColor=MUTED, borderWidth=.5,
            borderColor=LINE, borderPadding=7, backColor=SOFT,
        )),
    ])

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(LINE)
        canvas.line(16 * mm, 12 * mm, 194 * mm, 12 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(16 * mm, 8 * mm, "Medical Report Analyzer")
        canvas.drawRightString(194 * mm, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
