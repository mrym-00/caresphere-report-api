from __future__ import annotations

import os

import cv2
import numpy as np
from paddleocr import PaddleOCR

from .models import OCRToken


class OCREngine:
    def __init__(self, language: str = "en", min_confidence: float = 0.45) -> None:
        self.min_confidence = min_confidence
        cv2.setNumThreads(1)
        self.engine = PaddleOCR(
            use_angle_cls=True, lang=language, show_log=False,
            use_gpu=False, cpu_threads=1, enable_mkldnn=False,
            rec_batch_num=1, cls_batch_num=1,
            det_limit_side_len=int(os.getenv("OCR_DET_MAX_SIDE", "960")),
        )

    def extract(self, image: np.ndarray) -> list[OCRToken]:
        result = self.engine.ocr(image, cls=True)
        page_result = result[0] if result else []
        tokens: list[OCRToken] = []
        for item in page_result or []:
            box, recognition = item
            text, confidence = recognition
            text, confidence = str(text).strip(), float(confidence)
            if not text or confidence < self.min_confidence:
                continue
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            tokens.append(OCRToken(text, confidence, [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))]))
        return tokens
