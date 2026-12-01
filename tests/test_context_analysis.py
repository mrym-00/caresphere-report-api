import unittest

from ocr_pipeline.analysis import (
    apply_document_type_fallback,
    enforce_table_results,
    infer_document_type,
    normalize_analysis,
    parse_json_response,
)
from ocr_pipeline.context import build_llm_context


class ContextBuilderTests(unittest.TestCase):
    def test_text_document_omits_layout_noise_and_footer(self):
        document = {
            "source": {"file_name": "scan.png", "page_count": 1},
            "blocks": [
                {"block_id": "p1_b1", "page": 1, "type": "heading", "bbox": [1, 2, 3, 4],
                 "confidence": 0.99, "content": {"text": "ULTRASOUND", "lines": []}},
                {"block_id": "p1_b2", "page": 1, "type": "paragraph", "bbox": [1, 5, 3, 8],
                 "confidence": 0.98, "content": {"text": "No abnormality seen.", "lines": []}},
                {"block_id": "p1_b3", "page": 1, "type": "footer", "bbox": [1, 9, 3, 10],
                 "confidence": 0.99, "content": {"text": "Page 1"}},
            ],
        }
        context = build_llm_context(document)
        self.assertEqual(context["content_mode"], "text")
        self.assertEqual(len(context["content"]), 2)
        self.assertNotIn("bbox", context["content"][0])
        self.assertNotIn("lines", context["content"][1])

    def test_hybrid_document_keeps_authoritative_table_flag(self):
        document = {
            "source": {"file_name": "mixed.png", "page_count": 1},
            "blocks": [
                {"block_id": "p1_b1", "page": 1, "type": "paragraph", "confidence": 0.99,
                 "content": {"text": "Clinical notes"}},
                {"block_id": "p1_b2", "page": 1, "type": "table", "confidence": 0.98,
                 "content": {"rows": [{
                     "test": "Hemoglobin", "value": "11.7", "unit": "g/dL",
                     "reference_range": "12.00-16.00", "flag": "LOW",
                     "row_type": "result", "bbox": [1, 2, 3, 4], "confidence": 0.99,
                 }]}},
            ],
        }
        context = build_llm_context(document)
        self.assertEqual(context["content_mode"], "hybrid")
        row = context["content"][1]["rows"][0]
        self.assertEqual(row["flag"], "LOW")
        self.assertNotIn("bbox", row)
        self.assertNotIn("confidence", row)


class AnalysisContractTests(unittest.TestCase):
    def test_normalizes_unstable_llm_shape(self):
        value = {"document_type": "CBC", "overall_status": "abnormal", "results": {"bad": "shape"}}
        result = normalize_analysis(value, "table")
        self.assertEqual(result["overall_status"], "ABNORMAL")
        self.assertEqual(result["content_mode"], "table")
        self.assertIsInstance(result["results"], list)
        self.assertIn("disclaimer", result)

    def test_parses_json_from_extra_model_text(self):
        parsed = parse_json_response('analysis follows: {"overall_status":"NORMAL"} done')
        self.assertEqual(parsed["overall_status"], "NORMAL")

    def test_deterministic_flag_overrides_llm_and_forces_abnormal(self):
        analysis = normalize_analysis({
            "overall_status": "NORMAL",
            "results": [{"test": "Hemoglobin", "status": "NORMAL", "explanation": "LLM text"}],
        }, "table")
        context = {"content": [{
            "block_id": "p1_b2", "type": "table", "rows": [{
                "row_type": "result", "test": "Hemoglobin", "value": "11.7",
                "unit": "g/dL", "reference_range": "12.00-16.00", "flag": "LOW",
            }],
        }]}
        result = enforce_table_results(analysis, context)
        self.assertEqual(result["results"][0]["status"], "LOW")
        self.assertEqual(result["overall_status"], "ABNORMAL")
        self.assertEqual(result["results"][0]["source_block_id"], "p1_b2")

    def test_attaches_phase_ranges_to_primary_result(self):
        analysis = normalize_analysis({"overall_status": "REVIEW_REQUIRED"}, "table")
        context = {"content": [{
            "block_id": "p1_b1", "type": "table", "rows": [
                {"row_type": "result", "test": "LH", "value": "4.82", "unit": "mIU/mL"},
                {"row_type": "reference_detail", "applies_to": "LH",
                 "label": "Follicular phase:", "reference_range": "1.0-12.0"},
                {"row_type": "reference_detail", "applies_to": "LH",
                 "label": "Ovulatory phase:", "reference_range": "17.0-77.0"},
            ],
        }]}
        result = enforce_table_results(analysis, context)
        self.assertEqual(result["results"][0]["reference_ranges"], [
            {"label": "Follicular phase", "range": "1.0-12.0"},
            {"label": "Ovulatory phase", "range": "17.0-77.0"},
        ])

    def test_infers_combined_report_type_when_llm_returns_unknown(self):
        context = {"content": [
            {"type": "heading", "text": "HEMATOLOGY REPORT"},
            {"type": "table", "rows": [
                {"row_type": "result", "test": "WBC (TLC)"},
                {"row_type": "result", "test": "Hemoglobin"},
                {"row_type": "result", "test": "Testosterone"},
            ]},
        ]}
        self.assertEqual(infer_document_type(context), "Hematology and Special Chemistry Report")
        analysis = {"document_type": "Unknown medical document"}
        self.assertEqual(
            apply_document_type_fallback(analysis, context)["document_type"],
            "Hematology and Special Chemistry Report",
        )

    def test_keeps_specific_llm_document_type(self):
        analysis = {"document_type": "Clinical Biochemistry Report"}
        context = {"content": [{"type": "table", "rows": []}]}
        self.assertEqual(
            apply_document_type_fallback(analysis, context)["document_type"],
            "Clinical Biochemistry Report",
        )


if __name__ == "__main__":
    unittest.main()
