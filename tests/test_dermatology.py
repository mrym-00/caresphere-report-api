"""Exercise upload, preview, inference and stale-result clearing together."""
import io
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from streamlit.testing.v1 import AppTest


class Upload(io.BytesIO):
    name = "synthetic-test.png"

    @property
    def size(self):
        return len(self.getvalue())


def test_uploaded_image_is_analyzed_and_bad_replacement_clears_result():
    image_bytes = io.BytesIO()
    Image.new("RGB", (224, 224), (180, 140, 120)).save(image_bytes, format="PNG")
    with patch("streamlit.file_uploader", return_value=Upload(image_bytes.getvalue())) as upload:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "pages" / "Dermatology.py")).run(timeout=120)
        assert not app.exception
        app.button[0].click().run(timeout=120)
        assert not app.exception
        assert "skin_result" in app.session_state
        assert 0 <= app.session_state.skin_result["score"] <= 1
        upload.return_value = Upload(b"not a valid image")
        app.run(timeout=120)
        assert not app.exception
        assert app.error
        assert "skin_result" not in app.session_state


def test_empty_upload_does_not_load_model():
    with patch("streamlit.file_uploader", return_value=None):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "pages" / "Dermatology.py")).run(timeout=120)
        assert not app.exception
        assert len(app.button) == 0
        assert "skin_result" not in app.session_state
