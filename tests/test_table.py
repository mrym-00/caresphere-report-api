import unittest

from ocr_pipeline.models import OCRToken, TextLine
from ocr_pipeline.table import TableExtractor, add_flags, parse_range, repair_numeric_range


def token(text, x0, y0, x1, y1, confidence=0.99):
    return OCRToken(text, confidence, [x0, y0, x1, y1])


class TableExtractionTests(unittest.TestCase):
    def test_repairs_joined_ranges_without_greedy_split(self):
        self.assertEqual(repair_numeric_range("80.00100.00"), "80.00-100.00")
        self.assertEqual(parse_range("150.00450.00"), (150.0, 450.0))

    def test_inserts_missing_range_separator(self):
        self.assertEqual(repair_numeric_range("32.00 36.00"), "32.00-36.00")
        self.assertEqual(repair_numeric_range("32.00  -  36.00"), "32.00-36.00")

    def test_maps_cells_by_x_coordinate(self):
        header = TextLine([
            token("TEST", 10, 10, 50, 25), token("REFERENCE RANGE", 200, 10, 330, 25),
            token("UNIT", 380, 10, 430, 25), token("RESULT", 500, 10, 560, 25),
        ])
        body = [TextLine([
            token("Hemoglobin", 10, 40, 100, 55), token("12.00", 205, 40, 250, 55),
            token("16.00", 280, 40, 325, 55), token("g/dL", 385, 40, 425, 55),
            token("11.7", 505, 40, 540, 55),
        ])]
        table = TableExtractor().extract(header, body, 700)
        add_flags(table)
        row = table["rows"][0]
        self.assertEqual(row["test"], "Hemoglobin")
        self.assertEqual(row["reference_range"], "12.00-16.00")
        self.assertEqual(row["value"], "11.7")
        self.assertEqual(row["flag"], "LOW")

    def test_phase_range_is_semantically_remapped(self):
        header = TextLine([
            token("TEST", 10, 10, 50, 25), token("REFERENCE RANGE", 200, 10, 330, 25),
            token("UNIT", 400, 10, 440, 25), token("RESULT", 520, 10, 580, 25),
        ])
        body = [
            TextLine([token("LH", 10, 40, 30, 55), token("mIU/mL", 400, 40, 460, 55), token("4.82", 520, 40, 555, 55)]),
            TextLine([token("Follicular phase", 210, 70, 330, 85), token("1.0-12.0", 400, 70, 465, 85)]),
        ]
        rows = TableExtractor().extract(header, body, 700)["rows"]
        self.assertEqual(rows[1]["label"], "Follicular phase")
        self.assertEqual(rows[1]["reference_range"], "1.0-12.0")
        self.assertEqual(rows[1]["applies_to"], "LH")


if __name__ == "__main__":
    unittest.main()
