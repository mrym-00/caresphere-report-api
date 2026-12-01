from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from .models import OCRToken


if os.name == "nt" and shutil.which("tesseract") is None:
    windows_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if windows_tesseract.exists():
        pytesseract.pytesseract.tesseract_cmd = str(windows_tesseract)


class OCREngine:
    """Lightweight Tesseract OCR suitable for free, memory-limited hosting."""

    def __init__(self, language: str = "en", min_confidence: float = 0.45) -> None:
        self.language = {"en": "eng"}.get(language, language)
        self.min_confidence = min_confidence * 100
        self.page_segmentation_mode = int(os.getenv("OCR_PSM", "11"))
        self.timeout_seconds = int(os.getenv("OCR_TIMEOUT_SECONDS", "90"))
        cv2.setNumThreads(1)

    def extract(self, image: np.ndarray) -> list[OCRToken]:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(
            rgb_image,
            lang=self.language,
            config=f"--oem 1 --psm {self.page_segmentation_mode}",
            output_type=Output.DICT,
            timeout=self.timeout_seconds,
        )

        tokens: list[OCRToken] = []
        for index, raw_text in enumerate(data.get("text", [])):
            text = str(raw_text).strip()
            try:
                confidence = float(data["conf"][index])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            if not text or confidence < self.min_confidence:
                continue

            left = int(data["left"][index])
            top = int(data["top"][index])
            width = int(data["width"][index])
            height = int(data["height"][index])
            tokens.append(
                OCRToken(
                    text=text,
                    confidence=confidence / 100,
                    bbox=[left, top, left + width, top + height],
                )
            )
        return tokens
