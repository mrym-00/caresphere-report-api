from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .analysis import GroqReportAnalyzer
from .context import build_llm_context
from .pipeline import DocumentPipeline
from .presenter import render_readable_analysis


DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


class ReportAnalysisService:
    """Reusable application service shared by HTTP, CLI, or other interfaces."""

    def __init__(
        self,
        pipeline: DocumentPipeline | None = None,
        analyzer: Any | None = None,
        model: str | None = None,
    ) -> None:
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        self.pipeline = pipeline or DocumentPipeline()
        self.analyzer = analyzer or GroqReportAnalyzer(model=self.model)

    def analyze_file(self, path: str | Path, include_evidence: bool = False) -> dict:
        if not os.getenv("GROQ_API_KEY") and isinstance(self.analyzer, GroqReportAnalyzer):
            raise RuntimeError("GROQ_API_KEY is not configured on the server")

        document = self.pipeline.process(path)
        context = build_llm_context(document)
        analysis = self.analyzer.analyze(context)
        response = {
            "status": "success",
            "source": document.get("source", {}),
            "analysis": analysis,
            "readable_markdown": render_readable_analysis(analysis),
            "processing": {
                "content_mode": context["content_mode"],
                "model": self.model,
                "included_blocks": len(context["content"]),
                "llm_input_characters": len(json.dumps(context, ensure_ascii=False)),
            },
        }
        if include_evidence:
            response["evidence"] = document
        return response
