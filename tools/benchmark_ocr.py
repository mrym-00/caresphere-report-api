"""Measure OCR-only memory without using Groq or patient documents.

Install psutil to use this diagnostic. A Windows run is indicative only; use the
Linux container with a 512 MiB limit to verify Render Free compatibility.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-cache", type=Path, help="Existing PaddleOCR whl directory")
    parser.add_argument("--small-batches", action="store_true", help="Process one text crop per OCR batch")
    parser.add_argument("--det-max-side", type=int, default=960)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    process = psutil.Process()
    stop = threading.Event()
    peak = [process.memory_info().rss]

    def sample():
        while not stop.wait(0.02):
            peak[0] = max(peak[0], process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    started = time.monotonic()
    try:
        import cv2
        import numpy as np
        from paddleocr import PaddleOCR

        options = dict(use_angle_cls=True, lang="en", show_log=False,
                       use_gpu=False, cpu_threads=1, enable_mkldnn=False,
                       det_limit_side_len=args.det_max_side)
        if args.small_batches:
            options.update(rec_batch_num=1, cls_batch_num=1)
        if args.model_cache:
            models = {
                "det_model_dir": "det/en/en_PP-OCRv3_det_infer",
                "rec_model_dir": "rec/en/en_PP-OCRv4_rec_infer",
                "cls_model_dir": "cls/ch_ppocr_mobile_v2.0_cls_infer",
            }
            for key, relative in models.items():
                directory = args.model_cache / relative
                if not (directory / "inference.pdmodel").is_file():
                    raise FileNotFoundError(f"Missing cached weights: {directory}")
                options[key] = str(directory)
        engine = PaddleOCR(**options)
        initialized_rss = process.memory_info().rss
        image = np.full((1600, 1200, 3), 255, dtype=np.uint8)
        cv2.putText(image, "Synthetic test document", (60, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        engine.ocr(image, cls=True)
        peak[0] = max(peak[0], process.memory_info().rss)
        print(json.dumps({
            "scope": "OCR only; excludes API and Groq client overhead",
            "platform": os.name,
            "small_batches": args.small_batches,
            "det_max_side": args.det_max_side,
            "initialized_rss_mib": round(initialized_rss / 1024 ** 2, 1),
            "sampled_peak_rss_mib": round(peak[0] / 1024 ** 2, 1),
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "free_plan_limit_mib": 512,
        }, indent=2), flush=True)
    finally:
        stop.set()
        monitor.join()


if __name__ == "__main__":
    main()
