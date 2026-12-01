from __future__ import annotations

from collections import Counter
from pathlib import Path

from .input import load_pages, prepare_for_ocr
from .layout import LayoutAnalyzer
from .ocr import OCREngine


class DocumentPipeline:
    def __init__(self, language: str = "en", min_confidence: float = 0.45) -> None:
        self.ocr = OCREngine(language=language, min_confidence=min_confidence)
        self.layout = LayoutAnalyzer()

    def process(self, source: str | Path) -> dict:
        source = Path(source)
        pages = load_pages(source)
        all_blocks, page_info = [], []
        for page_number, original in enumerate(pages, 1):
            image = prepare_for_ocr(original)
            height, width = image.shape[:2]
            tokens = self.ocr.extract(image)
            blocks = self.layout.analyze(tokens, page_number, width, height)
            all_blocks.extend(block.to_dict() for block in blocks)
            page_info.append({"page": page_number, "width": width, "height": height, "ocr_tokens": len(tokens)})
        counts = Counter(block["type"] for block in all_blocks)
        return {
            "schema_version": "2.0",
            "source": {"file_name": source.name, "page_count": len(pages)},
            "pages": page_info,
            "summary": {"block_count": len(all_blocks), "block_types": dict(counts)},
            "blocks": all_blocks,
        }
