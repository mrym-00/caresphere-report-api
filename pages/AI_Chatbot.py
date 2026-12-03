"""Separate entry point for the CareSphere medical chatbot."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[1] / "chatbot" / "app.py"), run_name="__main__")
