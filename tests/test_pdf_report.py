import unittest

from ocr_pipeline.pdf_report import build_analysis_pdf


class PdfReportTests(unittest.TestCase):
    def test_builds_valid_nonempty_pdf(self):
        pdf = build_analysis_pdf({
            "document_type": "CBC / Hematology",
            "content_mode": "table",
            "overall_status": "ABNORMAL",
            "patient_info": {"name": "Test Patient", "age": "21"},
            "results": [{
                "test": "Hemoglobin", "value": "11.7", "unit": "g/dL",
                "reference_range": "12.00-16.00", "status": "LOW",
            }],
            "findings": [],
            "summary": "Hemoglobin is below the supplied reference range.",
            "recommendations": ["Discuss the result with your doctor."],
            "disclaimer": "Not a diagnosis.",
        })
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertIn(b"%%EOF", pdf[-1024:])
        self.assertGreater(len(pdf), 1500)


if __name__ == "__main__":
    unittest.main()
