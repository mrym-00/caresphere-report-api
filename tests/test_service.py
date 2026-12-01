import os
import unittest
from unittest.mock import patch

from ocr_pipeline.service import ReportAnalysisService


class FakePipeline:
    def process(self, path):
        return {
            "source": {"file_name": "sample.png", "page_count": 1},
            "blocks": [{
                "block_id": "p1_b1", "page": 1, "type": "paragraph",
                "confidence": 0.99, "content": {"text": "Normal examination."},
            }],
        }


class FakeAnalyzer:
    def analyze(self, context):
        return {
            "document_type": "Test report", "content_mode": context["content_mode"],
            "patient_info": {}, "results": [], "findings": [], "abnormalities": [],
            "overall_status": "NORMAL", "summary": "No abnormality identified.",
            "recommendations": [], "warnings": [], "disclaimer": "Not a diagnosis.",
        }


class ReportAnalysisServiceTests(unittest.TestCase):
    def test_returns_app_response_without_evidence_by_default(self):
        service = ReportAnalysisService(
            pipeline=FakePipeline(), analyzer=FakeAnalyzer(), model="test-model"
        )
        response = service.analyze_file("ignored.png")
        self.assertEqual(response["status"], "success")
        self.assertEqual(response["analysis"]["overall_status"], "NORMAL")
        self.assertIn("# Medical Report Analysis", response["readable_markdown"])
        self.assertNotIn("evidence", response)

    def test_can_include_full_ocr_evidence(self):
        service = ReportAnalysisService(
            pipeline=FakePipeline(), analyzer=FakeAnalyzer(), model="test-model"
        )
        response = service.analyze_file("ignored.png", include_evidence=True)
        self.assertIn("blocks", response["evidence"])


if __name__ == "__main__":
    unittest.main()
