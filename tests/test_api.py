import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import api


class FakeService:
    def analyze_file(self, path, include_evidence=False):
        assert Path(path).read_bytes() == b"sample"
        return {"status": "success", "analysis": {"summary": "Test result"}}


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {
            "GROQ_API_KEY": "test-key", "REPORT_API_TOKEN": "test-token",
        })
        self.environment.start()
        self.service = patch.object(api, "ReportAnalysisService", return_value=FakeService())
        self.service.start()
        self.client = TestClient(api.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.service.stop()
        self.environment.stop()

    def upload(self, filename="report.png", content=b"sample", token="test-token"):
        return self.client.post(
            "/api/v1/reports/analyze",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": (filename, content)},
        )

    def test_health_is_public(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_rejects_invalid_token(self):
        self.assertEqual(self.upload(token="wrong").status_code, 401)

    def test_upload_returns_analysis(self):
        response = self.upload()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["analysis"]["summary"], "Test result")

    def test_rejects_unsupported_file(self):
        self.assertEqual(self.upload(filename="report.exe").status_code, 415)

    def test_rejects_oversized_file(self):
        with patch.object(api, "MAX_UPLOAD_BYTES", 3):
            self.assertEqual(self.upload().status_code, 413)

    def test_failure_does_not_return_internal_details(self):
        with patch.object(FakeService, "analyze_file", side_effect=RuntimeError("private detail")):
            response = self.upload()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private detail", response.text)


if __name__ == "__main__":
    unittest.main()
