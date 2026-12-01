from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


SUPPORTED_IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_pages(path: str | Path, dpi: int = 220) -> list[np.ndarray]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input file does not exist: {source}")
    suffix = source.suffix.lower()
    if suffix in SUPPORTED_IMAGES:
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"OpenCV could not read image: {source}")
        return [image]
    if suffix == ".pdf":
        try:
            import pypdfium2 as pdfium
        except ImportError as exc:
            raise RuntimeError("PDF input requires pypdfium2") from exc
        document = pdfium.PdfDocument(str(source))
        pages: list[np.ndarray] = []
        for page in document:
            bitmap = page.render(scale=dpi / 72)
            rgb = np.asarray(bitmap.to_pil().convert("RGB"))
            pages.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return pages
    raise ValueError(f"Unsupported input format: {suffix}")


def prepare_for_ocr(image: np.ndarray) -> np.ndarray:
    """Improve faint scans while retaining table rules and punctuation."""
    _, width = image.shape[:2]
    if width < 1200:
        scale = 1200 / width
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)
