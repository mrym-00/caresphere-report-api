from __future__ import annotations

import json
import re
from typing import Any


VALID_STATUSES = {"NORMAL", "ABNORMAL", "REVIEW_REQUIRED", "UNKNOWN"}
REQUIRED_LISTS = ("results", "findings", "abnormalities", "recommendations", "warnings")


def infer_document_type(context: dict) -> str:
    """Infer a useful label when the LLM returns an unknown document type."""
    text_parts: list[str] = []
    tests: list[str] = []
    for block in context.get("content", []):
        if block.get("type") in {"heading", "paragraph"}:
            text_parts.append(str(block.get("text", "")))
        elif block.get("type") == "table":
            for row in block.get("rows", []):
                if row.get("row_type") == "result" and row.get("test"):
                    tests.append(str(row["test"]))

    text = " ".join(text_parts).casefold()
    test_text = " ".join(tests).casefold()

    if "pelvic ultrasound" in text:
        return "Pelvic Ultrasound Report"
    if "ultrasound" in text or "sonography" in text:
        return "Ultrasound Report"
    if "mri" in text or "magnetic resonance" in text:
        return "MRI Report"
    if "ct scan" in text or "computed tomography" in text:
        return "CT Scan Report"
    if "x-ray" in text or "x ray" in text or "radiograph" in text:
        return "X-Ray Report"

    hematology_markers = {
        "hematology", "cbc", "wbc", "hemoglobin", "platelet", "rbc",
        "neutrophil", "lymphocyte", "mcv", "mch", "mchc",
    }
    chemistry_markers = {
        "special chemistry", "testosterone", "lh", "fsh", "prolactin",
        "estradiol", "progesterone", "tsh", "cortisol",
    }
    combined = f"{text} {test_text}"
    has_hematology = any(re.search(rf"\b{re.escape(marker)}\b", combined) for marker in hematology_markers)
    has_chemistry = any(re.search(rf"\b{re.escape(marker)}\b", combined) for marker in chemistry_markers)
    if has_hematology and has_chemistry:
        return "Hematology and Special Chemistry Report"
    if has_hematology:
        return "Hematology / CBC Report"
    if has_chemistry:
        return "Hormonal / Special Chemistry Report"
    if "urinalysis" in combined or "urine examination" in combined:
        return "Urinalysis Report"
    if "lipid profile" in combined:
        return "Lipid Profile Report"
    if tests:
        return "Laboratory Report"
    return "Medical Report"


def apply_document_type_fallback(analysis: dict, context: dict) -> dict:
    current = str(analysis.get("document_type") or "").strip().casefold()
    unknown_labels = {
        "", "unknown", "unknown medical document", "medical document",
        "unclassified medical document", "not determined",
    }
    if current in unknown_labels:
        analysis["document_type"] = infer_document_type(context)
    return analysis


def parse_json_response(raw: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM response must be a JSON object")
    return value


def normalize_analysis(value: dict, content_mode: str) -> dict:
    """Enforce one stable output contract for text, table, and hybrid reports."""
    normalized: dict[str, Any] = {
        "schema_version": "1.0",
        "document_type": str(value.get("document_type") or "Unknown medical document"),
        "content_mode": content_mode,
        "patient_info": value.get("patient_info") if isinstance(value.get("patient_info"), dict) else {},
    }
    for field in REQUIRED_LISTS:
        item = value.get(field, [])
        normalized[field] = item if isinstance(item, list) else [str(item)]

    status = str(value.get("overall_status") or "UNKNOWN").upper()
    normalized["overall_status"] = status if status in VALID_STATUSES else "UNKNOWN"
    normalized["summary"] = str(value.get("summary") or "")
    normalized["disclaimer"] = str(
        value.get("disclaimer")
        or "This automated analysis is informational and is not a medical diagnosis."
    )
    return normalized


def enforce_table_results(analysis: dict, context: dict) -> dict:
    """Guarantee completeness and preserve Python-calculated lab statuses."""
    authoritative_rows: list[tuple[str, dict, list[dict]]] = []
    for block in context.get("content", []):
        if block.get("type") != "table":
            continue
        detail_ranges: dict[str, list[dict]] = {}
        for detail in block.get("rows", []):
            applies_to = detail.get("applies_to")
            label = detail.get("label")
            reference_range = detail.get("reference_range")
            if detail.get("row_type") == "reference_detail" and applies_to and label and reference_range:
                detail_ranges.setdefault(str(applies_to).casefold(), []).append({
                    "label": str(label).rstrip(":"),
                    "range": reference_range,
                })
        for row in block.get("rows", []):
            if row.get("row_type") == "result" and row.get("test"):
                ranges = detail_ranges.get(str(row["test"]).casefold(), [])
                authoritative_rows.append((block["block_id"], row, ranges))
    if not authoritative_rows:
        return analysis

    llm_results = analysis.get("results", [])
    merged_results = []
    abnormal_entries = list(analysis.get("abnormalities", []))
    has_numeric_abnormality = False

    for block_id, row, phase_ranges in authoritative_rows:
        test_name = str(row["test"])
        match = next((
            item for item in llm_results
            if isinstance(item, dict)
            and str(item.get("test", "")).casefold() == test_name.casefold()
            and item.get("source_block_id", block_id) == block_id
        ), {})
        status = str(row.get("flag") or "UNKNOWN").upper()
        if status not in {"NORMAL", "LOW", "HIGH"}:
            status = "UNKNOWN"
        result = {
            "test": test_name,
            "value": row.get("value", ""),
            "unit": row.get("unit", ""),
            "reference_range": row.get("reference_range", ""),
            "reference_ranges": phase_ranges,
            "status": status,
            "explanation": str(match.get("explanation") or ""),
            "source_block_id": block_id,
        }
        merged_results.append(result)
        if status in {"LOW", "HIGH"}:
            has_numeric_abnormality = True
            abnormal_entries.append({
                "type": "lab_result",
                "test": test_name,
                "status": status,
                "value": row.get("value", ""),
                "unit": row.get("unit", ""),
                "source_block_id": block_id,
            })

    analysis["results"] = merged_results
    analysis["abnormalities"] = abnormal_entries
    if has_numeric_abnormality:
        analysis["overall_status"] = "ABNORMAL"
    return analysis


class GroqReportAnalyzer:
    def __init__(self, model: str) -> None:
        self.model = model

    def analyze(self, context: dict) -> dict:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import PromptTemplate
        from langchain_groq import ChatGroq

        prompt = PromptTemplate.from_template(
            """You are a careful medical report extraction and explanation system.
The input is compact, layout-aware content from a text, table, or hybrid report.

Return ONLY one valid JSON object with exactly this top-level structure:
{{
  "document_type": "specific report type or Unknown medical document",
  "patient_info": {{"only_fields_explicitly_present": "value"}},
  "results": [
    {{
      "test": "", "value": "", "unit": "", "reference_range": "",
      "reference_ranges": [{{"label": "Follicular phase", "range": "1.0-12.0"}}],
      "status": "NORMAL|LOW|HIGH|UNKNOWN", "explanation": "",
      "source_block_id": ""
    }}
  ],
  "findings": [
    {{"area": "", "observation": "", "status": "NORMAL|ABNORMAL|UNCERTAIN",
      "explanation": "", "source_block_id": ""}}
  ],
  "abnormalities": [],
  "overall_status": "NORMAL|ABNORMAL|REVIEW_REQUIRED|UNKNOWN",
  "summary": "",
  "recommendations": [],
  "warnings": [],
  "disclaimer": "This automated analysis is informational and is not a medical diagnosis."
}}

Rules:
- Never invent a patient detail, result, diagnosis, or recommendation.
- Include every primary table result. Copy its value, unit, range, flag, and block ID.
- Include all phase-specific reference ranges with their labels.
- A supplied table flag is authoritative; do not recalculate or contradict it.
- If a table flag is absent, use UNKNOWN unless the correct reference context is explicit.
- Phase-specific hormone ranges are contextual. If patient phase is unknown, do not
  choose one phase or call the result normal/abnormal; use UNKNOWN and explain why.
- For narrative reports, use only explicit findings/impression to determine status.
- NORMAL requires explicit normal evidence. Ambiguous content is REVIEW_REQUIRED.
- Mention low-confidence OCR items in warnings.
- Keep explanations short and patient-friendly.

COMPACT REPORT CONTENT:
{context_json}
"""
        )
        llm = ChatGroq(model=self.model, temperature=0).bind(
            response_format={"type": "json_object"}
        )
        chain = prompt | llm | StrOutputParser()
        raw = chain.invoke({"context_json": json.dumps(context, ensure_ascii=False)})
        try:
            parsed = parse_json_response(raw)
        except (json.JSONDecodeError, ValueError):
            # One constrained retry handles rare truncated commas/quotes from a model
            # without repeating OCR or sending the full layout document.
            repair_prompt = PromptTemplate.from_template(
                """Repair the malformed JSON below. Preserve its meaning and values.
Return ONLY one valid JSON object with no markdown or commentary.

MALFORMED JSON:
{malformed_json}
"""
            )
            repair_chain = repair_prompt | llm | StrOutputParser()
            repaired = repair_chain.invoke({"malformed_json": raw})
            parsed = parse_json_response(repaired)
        normalized = normalize_analysis(parsed, context["content_mode"])
        normalized = apply_document_type_fallback(normalized, context)
        return enforce_table_results(normalized, context)
