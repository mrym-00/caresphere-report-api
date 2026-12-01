from __future__ import annotations

from typing import Any


TEXT_TYPES = {"heading", "paragraph"}


def _without_empty_values(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if value not in (None, "", [], {})}


def _compact_table(block: dict) -> dict:
    rows = []
    for row_number, row in enumerate(block.get("content", {}).get("rows", []), 1):
        compact = _without_empty_values({
            "row": row_number,
            "row_type": row.get("row_type"),
            "test": row.get("test"),
            "label": row.get("label"),
            "value": row.get("value"),
            "unit": row.get("unit"),
            "reference_range": row.get("reference_range"),
            "flag": row.get("flag"),
            "applies_to": row.get("applies_to"),
        })
        rows.append(compact)
    return {
        "block_id": block["block_id"],
        "page": block["page"],
        "type": "table",
        "rows": rows,
    }


def build_llm_context(document: dict, uncertainty_threshold: float = 0.75) -> dict:
    """Build a small, reading-order representation for the analysis LLM.

    Coordinates and per-line OCR details stay in the canonical document and are only
    represented here as warnings when confidence is low.
    """
    content: list[dict] = []
    uncertainty_warnings: list[dict] = []
    has_text = False
    has_table = False

    for block in document.get("blocks", []):
        block_type = block.get("type")
        if block_type in TEXT_TYPES:
            text = block.get("content", {}).get("text", "").strip()
            if text:
                has_text = True
                content.append({
                    "block_id": block["block_id"],
                    "page": block["page"],
                    "type": block_type,
                    "text": text,
                })
        elif block_type == "table":
            has_table = True
            content.append(_compact_table(block))

        confidence = block.get("confidence")
        if confidence is not None and confidence < uncertainty_threshold:
            uncertainty_warnings.append({
                "block_id": block.get("block_id"),
                "confidence": confidence,
                "message": "Low OCR confidence; verify against the source document.",
            })
        if block_type == "table":
            for row_number, row in enumerate(block.get("content", {}).get("rows", []), 1):
                row_confidence = row.get("confidence")
                if row_confidence is not None and row_confidence < uncertainty_threshold:
                    uncertainty_warnings.append({
                        "block_id": block.get("block_id"),
                        "row": row_number,
                        "confidence": row_confidence,
                        "message": "Low-confidence table row; verify its values.",
                    })

    if has_text and has_table:
        mode = "hybrid"
    elif has_table:
        mode = "table"
    else:
        mode = "text"

    return {
        "source": document.get("source", {}),
        "content_mode": mode,
        "content": content,
        "ocr_warnings": uncertainty_warnings,
    }
