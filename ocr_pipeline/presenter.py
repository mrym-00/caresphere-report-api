from __future__ import annotations

from typing import Any


def _text(value: Any, fallback: str = "Not available") -> str:
    if value in (None, "", [], {}):
        return fallback
    return str(value).replace("|", "\\|").strip()


def _status_label(status: Any) -> str:
    value = str(status or "UNKNOWN").upper()
    labels = {
        "NORMAL": "NORMAL",
        "ABNORMAL": "ABNORMAL",
        "LOW": "LOW",
        "HIGH": "HIGH",
        "UNCERTAIN": "UNCERTAIN",
        "REVIEW_REQUIRED": "REVIEW REQUIRED",
        "UNKNOWN": "NOT DETERMINED",
    }
    return labels.get(value, value.replace("_", " "))


def _render_items(items: list, empty_message: str) -> list[str]:
    if not items:
        return [empty_message]
    rendered = []
    for item in items:
        if isinstance(item, dict):
            useful = [f"{key.replace('_', ' ').title()}: {_text(value)}"
                      for key, value in item.items()
                      if key not in {"source_block_id", "type"} and value not in (None, "", [], {})]
            rendered.append("- " + "; ".join(useful))
        else:
            rendered.append(f"- {_text(item)}")
    return rendered


def render_readable_analysis(analysis: dict) -> str:
    """Render stable analysis JSON as patient-friendly Markdown for an app/UI."""
    lines = [
        "# Medical Report Analysis",
        "",
        f"**Report type:** {_text(analysis.get('document_type'))}",
        f"**Overall status:** {_status_label(analysis.get('overall_status'))}",
    ]

    patient = analysis.get("patient_info") or {}
    if patient:
        lines.extend(["", "## Patient Information", ""])
        for key, value in patient.items():
            lines.append(f"- **{key.replace('_', ' ').title()}:** {_text(value)}")

    results = analysis.get("results") or []
    if results:
        lines.extend([
            "", "## Test Results", "",
            "| Test | Value | Unit | Reference range | Status |",
            "|---|---:|---|---|---|",
        ])
        for result in results:
            phase_ranges = result.get("reference_ranges") or []
            range_display = result.get("reference_range")
            if not range_display and phase_ranges:
                range_display = "Phase-specific (listed below)"
            lines.append(
                f"| {_text(result.get('test'))} | {_text(result.get('value'))} | "
                f"{_text(result.get('unit'), '—')} | {_text(range_display, '—')} | "
                f"**{_status_label(result.get('status'))}** |"
            )
            if phase_ranges:
                lines.append(f"\n**Reference ranges for {_text(result.get('test'))}:**")
                for phase in phase_ranges:
                    lines.append(f"- {_text(phase.get('label'))}: {_text(phase.get('range'))}")
            explanation = result.get("explanation")
            if explanation:
                lines.append(f"\n**{_text(result.get('test'))}:** {_text(explanation)}")

    findings = analysis.get("findings") or []
    lines.extend(["", "## Findings", ""])
    if findings:
        for finding in findings:
            if isinstance(finding, dict):
                area = _text(finding.get("area"), "Finding")
                observation = _text(finding.get("observation"))
                status = _status_label(finding.get("status"))
                lines.append(f"### {area} — {status}")
                lines.append(observation)
                if finding.get("explanation"):
                    lines.append(f"\n{_text(finding['explanation'])}")
                lines.append("")
            else:
                lines.append(f"- {_text(finding)}")
    else:
        lines.append("No separate narrative findings were extracted.")

    lines.extend(["", "## Abnormal or Important Findings", ""])
    lines.extend(_render_items(analysis.get("abnormalities") or [], "No abnormality was identified from the available information."))

    lines.extend(["", "## Summary", "", _text(analysis.get("summary"), "No summary was generated.")])

    lines.extend(["", "## Recommendations", ""])
    lines.extend(_render_items(analysis.get("recommendations") or [], "No specific recommendation was provided."))

    warnings = analysis.get("warnings") or []
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(_render_items(warnings, ""))

    lines.extend(["", "---", "", _text(analysis.get("disclaimer"))])
    return "\n".join(lines).strip() + "\n"
