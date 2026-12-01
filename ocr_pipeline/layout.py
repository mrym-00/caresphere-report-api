from __future__ import annotations

import re
from statistics import median

from .models import DocumentBlock, OCRToken, TextLine
from .table import TableExtractor, add_flags


HEADER_WORDS = re.compile(r"\b(TEST|PARAMETER|REFERENCE\s*RANGE|UNIT|CURRENT\s*RESULT|RESULT)\b", re.I)
FOOTER_WORDS = re.compile(r"not valid|signature|lab technician|consultant pathologist|page \d+", re.I)


def _union_bbox(lines: list[TextLine]) -> list[int]:
    return [min(line.bbox[0] for line in lines), min(line.bbox[1] for line in lines),
            max(line.bbox[2] for line in lines), max(line.bbox[3] for line in lines)]


def group_lines(tokens: list[OCRToken]) -> list[TextLine]:
    if not tokens:
        return []
    tolerance = max(7.0, median(max(1, token.height) for token in tokens) * 0.72)
    rows: list[list[OCRToken]] = []
    centers: list[float] = []
    for token in sorted(tokens, key=lambda item: (item.cy, item.x0)):
        candidates = [(abs(token.cy - center), index) for index, center in enumerate(centers)]
        distance, index = min(candidates, default=(float("inf"), -1))
        if distance <= tolerance:
            rows[index].append(token)
            centers[index] = median(item.cy for item in rows[index])
        else:
            rows.append([token])
            centers.append(token.cy)
    return sorted([TextLine(sorted(row, key=lambda item: item.x0)) for row in rows],
                  key=lambda line: (line.bbox[1], line.bbox[0]))


def _is_table_header(line: TextLine) -> bool:
    matches = HEADER_WORDS.findall(line.text)
    normalized = line.text.lower().replace(" ", "")
    return len(matches) >= 2 or ("test" in normalized and ("reference" in normalized or "unit" in normalized))


def _is_heading(line: TextLine) -> bool:
    letters = [char for char in line.text if char.isalpha()]
    if not letters or len(line.text) > 100:
        return False
    uppercase_ratio = sum(char.isupper() for char in letters) / len(letters)
    return uppercase_ratio >= 0.78 or line.text.rstrip().endswith(":--")


class LayoutAnalyzer:
    def __init__(self) -> None:
        self.table_extractor = TableExtractor()

    def analyze(self, tokens: list[OCRToken], page: int, width: int, height: int) -> list[DocumentBlock]:
        lines = group_lines(tokens)
        if not lines:
            return []
        header_indexes = [index for index, line in enumerate(lines) if _is_table_header(line)]
        consumed: set[int] = set()
        blocks: list[DocumentBlock] = []
        counter = 1

        for position, header_index in enumerate(header_indexes):
            next_header = header_indexes[position + 1] if position + 1 < len(header_indexes) else len(lines)
            body: list[TextLine] = []
            previous_bottom = lines[header_index].bbox[3]
            for index in range(header_index + 1, next_header):
                line = lines[index]
                gap = line.bbox[1] - previous_bottom
                if line.bbox[1] > height * 0.88 or FOOTER_WORDS.search(line.text):
                    break
                if body and gap > max(55, median(max(1, item.bbox[3] - item.bbox[1]) for item in body) * 3.8):
                    break
                if body and _is_heading(line) and not re.search(r"\d", line.text):
                    break
                # Upper-case test names such as MCV/MCH are data rows, not section
                # headings. A new table header or a large vertical gap closes a table.
                body.append(line)
                previous_bottom = line.bbox[3]
            if not body:
                continue
            table = self.table_extractor.extract(lines[header_index], body, width)
            add_flags(table)
            table["header_text"] = lines[header_index].text
            table_lines = [lines[header_index], *body]
            blocks.append(DocumentBlock(
                f"p{page}_b{counter}", page, "table", _union_bbox(table_lines),
                sum(line.confidence for line in table_lines) / len(table_lines), table))
            counter += 1
            consumed.update(range(header_index, header_index + 1 + len(body)))

        remaining = [(index, line) for index, line in enumerate(lines) if index not in consumed]
        groups: list[tuple[str, list[TextLine]]] = []
        for _, line in remaining:
            if line.bbox[1] >= height * 0.88 or FOOTER_WORDS.search(line.text):
                block_type = "footer"
            elif _is_heading(line):
                block_type = "heading"
            else:
                block_type = "paragraph"
            if groups and groups[-1][0] == block_type:
                previous = groups[-1][1][-1]
                gap = line.bbox[1] - previous.bbox[3]
                if (block_type == "paragraph" and gap <= 32) or (block_type == "footer" and gap <= 38):
                    groups[-1][1].append(line)
                    continue
            groups.append((block_type, [line]))

        for block_type, block_lines in groups:
            blocks.append(DocumentBlock(
                f"p{page}_b{counter}", page, block_type, _union_bbox(block_lines),
                sum(line.confidence for line in block_lines) / len(block_lines),
                {"text": "\n".join(line.text for line in block_lines),
                 "lines": [{"text": line.text, "bbox": line.bbox, "confidence": round(line.confidence, 4)}
                           for line in block_lines]}))
            counter += 1
        blocks.sort(key=lambda block: (block.page, block.bbox[1], block.bbox[0]))
        for index, block in enumerate(blocks, 1):
            block.block_id = f"p{page}_b{index}"
        return blocks
