import unittest
from unittest.mock import patch

import numpy as np

from ocr_pipeline.ocr import OCREngine


class OCREngineTests(unittest.TestCase):
    @patch("ocr_pipeline.ocr.pytesseract.image_to_data")
    def test_converts_tesseract_words_to_ocr_tokens(self, image_to_data):
        image_to_data.return_value = {
            "text": ["Hemoglobin", "", "13.5", "unclear"],
            "conf": ["96", "-1", "88", "20"],
            "left": [10, 0, 120, 200],
            "top": [20, 0, 20, 20],
            "width": [90, 0, 40, 50],
            "height": [25, 0, 25, 25],
        }

        tokens = OCREngine(min_confidence=0.45).extract(
            np.zeros((100, 300, 3), dtype=np.uint8)
        )

        self.assertEqual([token.text for token in tokens], ["Hemoglobin", "13.5"])
        self.assertEqual(tokens[0].bbox, [10, 20, 100, 45])
        self.assertAlmostEqual(tokens[1].confidence, 0.88)


if __name__ == "__main__":
    unittest.main()
