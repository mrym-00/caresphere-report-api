from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from ocr_pipeline.pipeline import DocumentPipeline


def collect_text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(collect_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(collect_text(item) for item in value)
    return str(value) if isinstance(value, str) else ""


def normalized_words(payload: dict) -> set[str]:
    text = collect_text(payload.get("blocks") or [])
    return set(re.findall(r"[a-z0-9.]+", text.lower()))


def normalized_numbers(payload: dict) -> set[str]:
    text = collect_text(payload.get("blocks") or [])
    return set(re.findall(r"(?<![a-z])\d+(?:\.\d+)?", text.lower()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(".test_outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = DocumentPipeline()
    for number in (1, 2, 3):
        report = args.source_dir / f"report_{number}.png"
        current = pipeline.process(report)
        previous_path = args.source_dir / f"report_{number}_output.json"
        previous = json.loads(previous_path.read_text(encoding="utf-8"))

        output = args.output_dir / f"report_{number}_tesseract_ocr.json"
        output.write_text(json.dumps(current, indent=2), encoding="utf-8")

        current_words = normalized_words(current)
        previous_words = normalized_words(previous)
        overlap = len(current_words & previous_words)
        recall = overlap / len(previous_words) if previous_words else 0
        current_numbers = normalized_numbers(current)
        previous_numbers = normalized_numbers(previous)
        number_overlap = len(current_numbers & previous_numbers)
        number_recall = (
            number_overlap / len(previous_numbers) if previous_numbers else 0
        )
        token_count = sum(
            int(page.get("ocr_tokens", 0)) for page in current.get("pages") or []
        )
        print(
            f"report_{number}: tokens={token_count}, "
            f"blocks={len(current.get('blocks') or [])}, "
            f"previous_blocks={len(previous.get('blocks') or [])}, "
            f"word_recall={recall:.1%}, numeric_recall={number_recall:.1%}"
        )


if __name__ == "__main__":
    main()
