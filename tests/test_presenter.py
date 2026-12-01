import unittest

from ocr_pipeline.presenter import render_readable_analysis


class ReadablePresenterTests(unittest.TestCase):
    def test_renders_results_findings_and_summary(self):
        analysis = {
            "document_type": "CBC",
            "overall_status": "ABNORMAL",
            "patient_info": {"name": "Test Patient"},
            "results": [{
                "test": "Hemoglobin", "value": "11.7", "unit": "g/dL",
                "reference_range": "12.00-16.00", "status": "LOW",
                "explanation": "The measured value is below the supplied range.",
            }],
            "findings": [],
            "abnormalities": [{"test": "Hemoglobin", "status": "LOW"}],
            "summary": "Hemoglobin is low.",
            "recommendations": ["Discuss the result with your doctor."],
            "warnings": [],
            "disclaimer": "Not a diagnosis.",
        }
        rendered = render_readable_analysis(analysis)
        self.assertIn("# Medical Report Analysis", rendered)
        self.assertIn("**Overall status:** ABNORMAL", rendered)
        self.assertIn("| Hemoglobin | 11.7 | g/dL | 12.00-16.00 | **LOW** |", rendered)
        self.assertIn("## Summary", rendered)
        self.assertNotIn("source_block_id", rendered)

    def test_renders_phase_specific_ranges(self):
        rendered = render_readable_analysis({
            "document_type": "Hormonal report",
            "overall_status": "REVIEW_REQUIRED",
            "patient_info": {},
            "findings": [],
            "abnormalities": [],
            "summary": "Phase is unknown.",
            "recommendations": [],
            "warnings": [],
            "results": [{
                "test": "LH", "value": "4.82", "unit": "mIU/mL", "status": "UNKNOWN",
                "reference_ranges": [
                    {"label": "Follicular phase", "range": "1.0-12.0"},
                    {"label": "Ovulatory phase", "range": "17.0-77.0"},
                ],
            }],
        })
        self.assertIn("Phase-specific (listed below)", rendered)
        self.assertIn("- Follicular phase: 1.0-12.0", rendered)
        self.assertIn("- Ovulatory phase: 17.0-77.0", rendered)


if __name__ == "__main__":
    unittest.main()
