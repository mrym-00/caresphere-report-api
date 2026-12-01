from __future__ import annotations

import re

from .models import OCRToken, TextLine


NUMBER = re.compile(r"(?<!\d)[-+]?\d+(?:[.,]\d+)?")


def repair_numeric_range(text: str) -> str:
    text = text.strip().replace("–", "-").replace("—", "-")
    number = r"[-+]?\d+(?:[.,]\d+)?"

    # OCR may detect both bounds but miss the printed dash.
    explicit_range = re.fullmatch(fr"({number})\s*-\s*({number})", text)
    if explicit_range:
        return f"{explicit_range.group(1)}-{explicit_range.group(2)}"
    whitespace_range = re.fullmatch(fr"({number})\s+({number})", text)
    if whitespace_range:
        return f"{whitespace_range.group(1)}-{whitespace_range.group(2)}"

    # Lab ranges in these reports use two decimal places. Restricting both sides
    # avoids the greedy split 80.00100.00 -> 80.001-00.00.
    joined = re.fullmatch(r"(\d+\.\d{2})(\d+\.\d{2})", text)
    if joined:
        return f"{joined.group(1)}-{joined.group(2)}"
    return re.sub(r"\s+", " ", text)


def _column_name(text: str) -> str | None:
    value = re.sub(r"[^a-z]", "", text.lower())
    if value == "test" or "parameter" in value:
        return "test"
    if "reference" in value or value in {"range", "normalrange"}:
        return "reference_range"
    if value == "unit":
        return "unit"
    if "result" in value or value in {"value", "currentvalue"}:
        return "value"
    return None


def normalize_unit(text: str) -> str:
    compact = re.sub(r"[^a-z0-9]", "", text.lower())
    # Frequent PaddleOCR substitutions for the printed unit "g/dl".
    if compact in {"1p6", "ip6", "1pd", "ipd"}:
        return "g/dL"
    return text


class TableExtractor:
    """Reconstruct tables from token coordinates, not OCR reading order."""

    def extract(self, header: TextLine, body: list[TextLine], page_width: int) -> dict:
        anchors: dict[str, float] = {}
        for token in sorted(header.tokens, key=lambda t: t.x0):
            name = _column_name(token.text)
            if name:
                anchors[name] = token.cx
        anchors.setdefault("test", max(0.04 * page_width, header.bbox[0]))
        anchors.setdefault("reference_range", 0.32 * page_width)
        anchors.setdefault("unit", 0.47 * page_width)
        anchors.setdefault("value", 0.60 * page_width)

        order = [name for name, _ in sorted(anchors.items(), key=lambda item: item[1])]
        positions = [anchors[name] for name in order]
        boundaries = [(positions[i] + positions[i + 1]) / 2 for i in range(len(positions) - 1)]
        rows: list[dict] = []
        last_test: str | None = None
        for line in body:
            cells: dict[str, list[OCRToken]] = {name: [] for name in order}
            for token in line.tokens:
                index = sum(token.cx > boundary for boundary in boundaries)
                cells[order[index]].append(token)
            values = {
                name: repair_numeric_range(" ".join(t.text for t in sorted(cell_tokens, key=lambda t: t.x0)))
                for name, cell_tokens in cells.items()
            }
            if not any(values.values()):
                continue
            test, reference = values.get("test", ""), values.get("reference_range", "")
            unit, value = normalize_unit(values.get("unit", "")), values.get("value", "")
            is_primary = bool(test and (value or unit))
            if is_primary:
                last_test = test
            row = {
                "test": test or None,
                "reference_range": reference or None,
                "unit": unit or None,
                "value": value or None,
                "row_type": "result" if is_primary else "reference_detail",
                "applies_to": last_test if not is_primary else None,
                "bbox": line.bbox,
                "confidence": round(line.confidence, 4),
            }
            # Phase-based hormone ranges are indented below the main result. Their
            # numeric range often sits geometrically under the UNIT header; represent
            # its meaning explicitly while keeping the physical row intact.
            if not is_primary and reference and unit and parse_range(unit):
                row["label"] = reference.lstrip("*- ")
                row["reference_range"] = unit
                row["unit"] = None
            rows.append(row)
        return {
            "columns": order,
            "column_anchors": {key: round(value, 1) for key, value in anchors.items()},
            "rows": rows,
        }


def parse_range(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    numbers = NUMBER.findall(repair_numeric_range(text).replace(",", "."))
    if len(numbers) < 2:
        return None
    try:
        return float(numbers[0]), float(numbers[1])
    except ValueError:
        return None


def add_flags(table: dict) -> None:
    for row in table.get("rows", []):
        if row.get("row_type") != "result":
            continue
        numbers = NUMBER.findall((row.get("value") or "").replace(",", "."))
        bounds = parse_range(row.get("reference_range"))
        if not numbers or not bounds:
            row["flag"] = None
            continue
        value, (low, high) = float(numbers[0]), sorted(bounds)
        row["flag"] = "LOW" if value < low else "HIGH" if value > high else "NORMAL"
