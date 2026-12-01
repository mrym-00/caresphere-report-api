from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class OCRToken:
    text: str
    confidence: float
    bbox: list[int]

    @property
    def x0(self) -> int:
        return self.bbox[0]

    @property
    def y0(self) -> int:
        return self.bbox[1]

    @property
    def x1(self) -> int:
        return self.bbox[2]

    @property
    def y1(self) -> int:
        return self.bbox[3]

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass
class TextLine:
    tokens: list[OCRToken]

    @property
    def bbox(self) -> list[int]:
        return [min(t.x0 for t in self.tokens), min(t.y0 for t in self.tokens),
                max(t.x1 for t in self.tokens), max(t.y1 for t in self.tokens)]

    @property
    def text(self) -> str:
        return " ".join(t.text for t in sorted(self.tokens, key=lambda t: t.x0)).strip()

    @property
    def confidence(self) -> float:
        weights = [max(1, len(t.text)) for t in self.tokens]
        return sum(t.confidence * w for t, w in zip(self.tokens, weights)) / sum(weights)


@dataclass
class DocumentBlock:
    block_id: str
    page: int
    type: str
    bbox: list[int]
    confidence: float
    content: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["confidence"] = round(self.confidence, 4)
        return data
