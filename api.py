from __future__ import annotations

import os
import secrets
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from ocr_pipeline.input import SUPPORTED_IMAGES
from ocr_pipeline.service import ReportAnalysisService


load_dotenv()

ALLOWED_SUFFIXES = SUPPORTED_IMAGES | {".pdf"}
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "15")) * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("GROQ_API_KEY") or not os.getenv("REPORT_API_TOKEN"):
        raise RuntimeError("Configure GROQ_API_KEY and REPORT_API_TOKEN before starting the API")
    # Loading PaddleOCR once at startup avoids reloading its models per request.
    app.state.analysis_service = ReportAnalysisService()
    app.state.analysis_lock = threading.Lock()
    yield


app = FastAPI(
    title="Universal Medical Report Analysis API",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_origins != ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "medical-report-analysis"}


async def _save_upload(upload: UploadFile, destination: Path) -> None:
    total = 0
    with destination.open("wb") as output:
        while chunk := await upload.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
            output.write(chunk)


def require_api_token(request: Request) -> None:
    expected = os.getenv("REPORT_API_TOKEN", "")
    authorization = request.headers.get("Authorization", "")
    scheme, _, supplied = authorization.partition(" ")
    if not expected or scheme.lower() != "bearer" or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="A valid bearer token is required")


@app.post("/api/v1/reports/analyze", dependencies=[Depends(require_api_token)])
async def analyze_report(
    request: Request,
    file: UploadFile = File(...),
    include_evidence: bool = Query(False, description="Include full OCR/layout blocks in the response"),
) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        supported = ", ".join(sorted(ALLOWED_SUFFIXES))
        raise HTTPException(status_code=415, detail=f"Unsupported file type. Supported: {supported}")

    try:
        with tempfile.TemporaryDirectory(prefix="medical_report_") as temp_dir:
            upload_path = Path(temp_dir) / f"upload{suffix}"
            await _save_upload(file, upload_path)
            service: ReportAnalysisService = request.app.state.analysis_service
            lock: threading.Lock = request.app.state.analysis_lock

            def process() -> dict:
                # Paddle inference is kept single-file-at-a-time for predictable CPU/RAM use.
                with lock:
                    return service.analyze_file(upload_path, include_evidence=include_evidence)

            return await run_in_threadpool(process)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Report analysis failed. Please try again.") from exc
    finally:
        await file.close()
