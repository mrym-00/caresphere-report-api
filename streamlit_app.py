from __future__ import annotations

import hashlib
import html
import json
import base64
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Keep native image/OCR libraries within the free host's CPU and memory limits.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import streamlit as st
from dotenv import load_dotenv

from ocr_pipeline.service import ReportAnalysisService
from ocr_pipeline.pdf_report import build_analysis_pdf


load_dotenv()

UPLOAD_ROOT = Path(__file__).resolve().parent / ".streamlit_uploads"
SUPPORTED_TYPES = ["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"]

st.set_page_config(
    page_title="Medical Report Analyzer",
    page_icon="⚕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
      :root {
        --navy: #102a43; --blue: #176b87; --teal: #0f9d91;
        --ink: #223548; --muted: #6b7c8f; --line: #e3eaf1;
        --surface: #ffffff; --canvas: #f4f7fa;
      }
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: var(--canvas); color: var(--ink); }
      .block-container { max-width: 1180px; padding-top: 1.6rem; padding-bottom: 4rem; }
      header[data-testid="stHeader"] { background: transparent; }
      #MainMenu, footer, [data-testid="stToolbar"],
      [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"],
      [data-testid="stDecoration"], [data-testid="stAppCreatorAvatar"],
      [class*="viewerBadge"], [class*="_viewerBadge"],
      [data-testid="stSidebarNav"] { display: none !important; }

      .app-nav {
        display: flex; align-items: center; justify-content: space-between;
        background: white; border: 1px solid var(--line); border-radius: 18px;
        padding: .82rem 1.1rem; box-shadow: 0 5px 18px rgba(16,42,67,.05);
        margin-bottom: 1rem;
      }
      .brand { display: flex; align-items: center; gap: .75rem; }
      .brand-mark {
        width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center;
        color: white; font-size: 1.25rem; font-weight: 700;
        background: linear-gradient(145deg, var(--blue), var(--teal));
      }
      .brand-name { color: var(--navy); font-size: 1.05rem; font-weight: 700; }
      .brand-sub { color: var(--muted); font-size: .76rem; }
      .secure-label { color: #487067; font-size: .8rem; font-weight: 600; }

      .hero {
        position: relative; overflow: hidden; border-radius: 24px; padding: 2.6rem 2.8rem;
        color: white; background: linear-gradient(120deg, #102a43 0%, #155b78 57%, #0f9d91 100%);
        box-shadow: 0 18px 42px rgba(16,42,67,.18); margin-bottom: 1.2rem;
      }
      .hero:after {
        content: ''; position: absolute; width: 330px; height: 330px; border-radius: 50%;
        right: -90px; top: -170px; border: 55px solid rgba(255,255,255,.07);
      }
      .hero-kicker { font-size: .72rem; font-weight: 700; letter-spacing: .14em; opacity: .78; }
      .hero h1 { font-size: 2.35rem; line-height: 1.15; margin: .45rem 0 .7rem; max-width: 720px; }
      .hero p { font-size: 1rem; line-height: 1.65; max-width: 700px; opacity: .88; margin: 0; }
      .feature-row { display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.25rem; }
      .feature-pill {
        padding: .42rem .72rem; border-radius: 999px; font-size: .76rem; font-weight: 600;
        background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.18);
      }

      .section-card {
        background: white; border: 1px solid var(--line); border-radius: 18px;
        padding: 1.25rem 1.35rem; box-shadow: 0 5px 18px rgba(16,42,67,.045);
      }
      .upload-heading { color: var(--navy); font-weight: 700; font-size: 1.02rem; margin-bottom: .15rem; }
      .upload-copy { color: var(--muted); font-size: .83rem; margin-bottom: .75rem; }
      [data-testid="stFileUploaderDropzone"] {
        background: #f8fbfd; border: 1.5px dashed #a9c5d3; border-radius: 14px; padding: 1rem;
      }
      [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--blue); background: #f1f8fb; }
      .stButton > button[kind="primary"] {
        background: linear-gradient(100deg, var(--blue), var(--teal)); border: 0;
        border-radius: 11px; min-height: 44px; font-weight: 700;
        box-shadow: 0 6px 15px rgba(23,107,135,.18);
      }
      .stDownloadButton > button { border-radius: 10px; border-color: #cbd8e2; font-weight: 600; }
      .pdf-download {
        display: inline-flex; align-items: center; justify-content: center;
        min-height: 42px; padding: 0 1.05rem; border-radius: 10px;
        background: white; border: 1px solid #bfd0dc; color: var(--blue) !important;
        text-decoration: none !important; font-size: .85rem; font-weight: 700;
        box-shadow: 0 3px 10px rgba(16,42,67,.04); transition: all .15s ease;
      }
      .pdf-download:hover { background: #edf7fa; border-color: var(--blue); transform: translateY(-1px); }

      .report-head {
        display: flex; justify-content: space-between; gap: 1rem; align-items: center;
        background: white; border: 1px solid var(--line); border-radius: 18px;
        padding: 1.25rem 1.4rem; margin: 1.25rem 0 .8rem;
        box-shadow: 0 5px 18px rgba(16,42,67,.05);
      }
      .eyebrow { color: var(--teal); font-size: .7rem; font-weight: 700; letter-spacing: .12em; }
      .report-title { color: var(--navy); margin: .2rem 0 0; font-size: 1.5rem; font-weight: 700; }
      .report-mode { color: var(--muted); font-size: .82rem; margin-top: .2rem; }
      .status-badge {
        display: inline-flex; align-items: center; border-radius: 999px;
        padding: .52rem .9rem; font-size: .75rem; font-weight: 700; white-space: nowrap;
      }
      .status-normal { background: #e7f7f1; color: #08795b; border: 1px solid #bce8d8; }
      .status-abnormal, .status-high, .status-low { background: #fff0f0; color: #b4232c; border: 1px solid #f3c7ca; }
      .status-review_required, .status-unknown { background: #fff7e6; color: #9a6100; border: 1px solid #f2d8a2; }

      .info-grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(190px,1fr)); gap: .7rem; }
      .info-item { background: #f8fafc; border: 1px solid #e7edf3; border-radius: 12px; padding: .78rem .9rem; }
      .info-label { color: var(--muted); font-size: .68rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
      .info-value { color: var(--navy); font-size: .91rem; font-weight: 600; margin-top: .2rem; overflow-wrap: anywhere; }

      .summary-card { background: linear-gradient(120deg,#edf7fa,#edf9f6); border: 1px solid #cfe6e8; border-radius: 15px; padding: 1.15rem 1.2rem; line-height: 1.65; }
      .subheading { color: var(--navy); font-size: 1.03rem; font-weight: 700; margin: .15rem 0 .75rem; }
      .empty-state { color: var(--muted); text-align: center; padding: 2rem 1rem; background: #f9fbfc; border-radius: 12px; }

      .results-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 14px; background: white; }
      .results-table { width: 100%; border-collapse: collapse; font-size: .85rem; }
      .results-table th { background: #edf3f7; color: #40566b; text-align: left; padding: .75rem .85rem; font-size: .7rem; letter-spacing: .05em; text-transform: uppercase; }
      .results-table td { border-top: 1px solid #edf1f5; padding: .8rem .85rem; color: #31465a; vertical-align: top; }
      .results-table tr:hover td { background: #fbfdfe; }
      .test-name { font-weight: 700; color: var(--navy); }
      .value-strong { font-weight: 700; color: #173b55; }
      .range-main { color: #52697e; }
      .phase-list { margin-top: .35rem; display: grid; gap: .18rem; }
      .phase-row { color: #66798b; font-size: .75rem; white-space: nowrap; }
      .mini-status { display: inline-block; border-radius: 999px; padding: .28rem .52rem; font-size: .67rem; font-weight: 700; }

      .finding-card { background: white; border: 1px solid var(--line); border-left: 4px solid #7ca8bc; border-radius: 12px; padding: .9rem 1rem; margin-bottom: .65rem; }
      .finding-card.abnormal { border-left-color: #d24b55; }
      .finding-card.normal { border-left-color: #26a77a; }
      .finding-top { display: flex; justify-content: space-between; gap: .8rem; margin-bottom: .35rem; }
      .finding-area { font-weight: 700; color: var(--navy); }
      .finding-text { color: #465d71; font-size: .88rem; line-height: 1.55; }
      .finding-explanation { color: var(--muted); font-size: .8rem; margin-top: .35rem; }

      .alert-card { background: #fff7f7; border: 1px solid #f1ced1; border-radius: 12px; padding: .8rem .9rem; margin-bottom: .55rem; color: #7f3036; }
      .good-card { background: #eff9f5; border: 1px solid #cceadd; border-radius: 12px; padding: .9rem 1rem; color: #236c55; }
      .clean-list { margin: 0; padding-left: 1.15rem; color: #40566b; }
      .clean-list li { margin: .4rem 0; line-height: 1.5; }
      .disclaimer { color: #748596; font-size: .75rem; text-align: center; padding: 1.4rem .5rem .2rem; }
      div[data-baseweb="tab-list"] { gap: .35rem; }
      button[data-baseweb="tab"] { background: white; border-radius: 10px 10px 0 0; padding-left: 1rem; padding-right: 1rem; }

      @media (max-width: 700px) {
        .block-container { padding: .35rem .65rem 2.5rem; }
        .app-nav { display: none; }
        .hero {
          padding: 1.15rem 1.1rem; border-radius: 16px;
          margin: 0 0 .8rem; box-shadow: 0 8px 20px rgba(16,42,67,.14);
        }
        .hero:after {
          width: 180px; height: 180px; right: -75px; top: -105px;
          border-width: 32px;
        }
        .hero-kicker { font-size: .62rem; letter-spacing: .1em; }
        .hero h1 {
          font-size: 1.45rem; line-height: 1.15;
          margin: .3rem 0 .45rem; max-width: 290px;
        }
        .hero p { font-size: .84rem; line-height: 1.4; }
        .feature-row { display: none; }
        .secure-label { display: none; }
        .upload-heading { font-size: .96rem; }
        .upload-copy { font-size: .78rem; line-height: 1.35; }
        [data-testid="stFileUploaderDropzone"] { padding: .65rem; }
        .report-head { align-items: flex-start; flex-direction: column; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


class AnalysisWorker:
    """Serialize OCR requests to prevent concurrent memory spikes."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="report-ocr")
        self._service: ReportAnalysisService | None = None

    def _analyze(self, report_path: str) -> dict:
        if self._service is None:
            self._service = ReportAnalysisService()
        return self._service.analyze_file(Path(report_path))

    def analyze_file(self, report_path: Path) -> dict:
        return self._executor.submit(self._analyze, str(report_path)).result()


@st.cache_resource
def get_analysis_worker() -> AnalysisWorker:
    return AnalysisWorker()


def esc(value: Any, fallback: str = "Not available") -> str:
    if value in (None, "", [], {}):
        return html.escape(fallback)
    return html.escape(str(value))


def normalized_status(status: Any) -> str:
    value = str(status or "UNKNOWN").upper().replace(" ", "_")
    return value if value else "UNKNOWN"


def status_badge(status: Any, small: bool = False) -> str:
    value = normalized_status(status)
    label = {
        "REVIEW_REQUIRED": "REVIEW REQUIRED",
        "UNKNOWN": "NOT DETERMINED",
    }.get(value, value.replace("_", " "))
    css = "mini-status" if small else "status-badge"
    return f'<span class="{css} status-{value.lower()}">{esc(label)}</span>'


def patient_grid(patient: dict) -> str:
    if not patient:
        return '<div class="empty-state">No patient details were confidently extracted.</div>'
    items = "".join(
        f'<div class="info-item"><div class="info-label">{esc(key.replace("_", " ").title())}</div>'
        f'<div class="info-value">{esc(value)}</div></div>'
        for key, value in patient.items()
        if value not in (None, "")
    )
    return f'<div class="info-grid">{items}</div>'


def results_table(results: list[dict]) -> str:
    if not results:
        return '<div class="empty-state">No structured laboratory results were found in this report.</div>'
    rows = []
    for result in results:
        phase_ranges = result.get("reference_ranges") or []
        if phase_ranges:
            phases = "".join(
                f'<div class="phase-row"><strong>{esc(item.get("label"))}:</strong> {esc(item.get("range"))}</div>'
                for item in phase_ranges
            )
            reference = f'<span class="range-main">Phase-specific ranges</span><div class="phase-list">{phases}</div>'
        else:
            reference = f'<span class="range-main">{esc(result.get("reference_range"), "—")}</span>'
        rows.append(
            "<tr>"
            f'<td><span class="test-name">{esc(result.get("test"))}</span></td>'
            f'<td><span class="value-strong">{esc(result.get("value"))}</span></td>'
            f'<td>{esc(result.get("unit"), "—")}</td>'
            f'<td>{reference}</td>'
            f'<td>{status_badge(result.get("status"), small=True)}</td>'
            "</tr>"
        )
    return (
        '<div class="results-wrap"><table class="results-table">'
        '<thead><tr><th>Test</th><th>Value</th><th>Unit</th><th>Reference range</th><th>Status</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def findings_cards(findings: list) -> str:
    if not findings:
        return '<div class="empty-state">No separate narrative findings were extracted.</div>'
    cards = []
    for finding in findings:
        if not isinstance(finding, dict):
            cards.append(f'<div class="finding-card"><div class="finding-text">{esc(finding)}</div></div>')
            continue
        status = normalized_status(finding.get("status"))
        extra_class = " abnormal" if status == "ABNORMAL" else " normal" if status == "NORMAL" else ""
        explanation = ""
        if finding.get("explanation"):
            explanation = f'<div class="finding-explanation">{esc(finding["explanation"])}</div>'
        cards.append(
            f'<div class="finding-card{extra_class}"><div class="finding-top">'
            f'<span class="finding-area">{esc(finding.get("area"), "Finding")}</span>'
            f'{status_badge(status, small=True)}</div>'
            f'<div class="finding-text">{esc(finding.get("observation"))}</div>{explanation}</div>'
        )
    return "".join(cards)


def item_text(item: Any) -> str:
    if not isinstance(item, dict):
        return esc(item)
    parts = [
        f'<strong>{esc(key.replace("_", " ").title())}:</strong> {esc(value)}'
        for key, value in item.items()
        if key not in {"source_block_id", "type"} and value not in (None, "", [], {})
    ]
    return " · ".join(parts)


st.markdown(
    """
    <div class="app-nav">
      <div class="brand">
        <div class="brand-mark">⚕</div>
        <div><div class="brand-name">Medical Report Analyzer</div><div class="brand-sub">OCR & clinical document intelligence</div></div>
      </div>
      <div class="secure-label">Private processing &middot; Evidence-aware analysis</div>
    </div>
    <div class="hero">
      <div class="hero-kicker">AI-ASSISTED DOCUMENT REVIEW</div>
      <h1>Understand your medical report with clarity.</h1>
      <p>Upload a report and receive a structured overview of results, findings, important observations and recommended follow-up.</p>
      <div class="feature-row">
        <span class="feature-pill">Text reports</span><span class="feature-pill">Lab tables</span>
        <span class="feature-pill">Hybrid documents</span><span class="feature-pill">PDF & images</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="upload-heading">Upload a report</div><div class="upload-copy">Choose a clear PDF or image up to 15 MB. Your temporary upload is removed after analysis.</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("Medical report", type=SUPPORTED_TYPES, label_visibility="collapsed")

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    upload_id = hashlib.sha256(file_bytes).hexdigest()
    if st.session_state.get("upload_id") != upload_id:
        st.session_state["upload_id"] = upload_id
        st.session_state.pop("report_response", None)

    file_row, action_row = st.columns([3, 1])
    file_row.caption(f"Selected: **{uploaded.name}** · {len(file_bytes) / 1024:.1f} KB")
    analyze_clicked = action_row.button("Analyze report", type="primary", use_container_width=True)

    if analyze_clicked:
        suffix = Path(uploaded.name).suffix.lower()
        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
        report_path = UPLOAD_ROOT / f"{uuid.uuid4().hex}{suffix}"
        try:
            with st.status("Analyzing your report", expanded=True) as progress:
                st.write("Extracting document content")
                report_path.write_bytes(file_bytes)
                st.write("Reconstructing text and tables")
                response = get_analysis_worker().analyze_file(report_path)
                st.write("Preparing the structured review")
                st.session_state["report_response"] = response
                progress.update(label="Analysis complete", state="complete", expanded=False)
        except Exception as exc:
            logging.exception("Medical report analysis failed")
            st.error(f"Analysis failed: {exc}")
        finally:
            try:
                report_path.unlink(missing_ok=True)
            except OSError:
                pass

response = st.session_state.get("report_response")
if response:
    analysis = response["analysis"]
    status = normalized_status(analysis.get("overall_status"))
    st.markdown(
        f'<div class="report-head"><div><div class="eyebrow">ANALYSIS COMPLETE</div>'
        f'<div class="report-title">{esc(analysis.get("document_type"), "Medical report")}</div>'
        f'<div class="report-mode">{esc(analysis.get("content_mode", "unknown").title())} document</div></div>'
        f'{status_badge(status)}</div>',
        unsafe_allow_html=True,
    )

    source_name = Path(uploaded.name).stem if uploaded is not None else "medical_report"
    pdf_bytes = build_analysis_pdf(analysis)
    pdf_base64 = base64.b64encode(pdf_bytes).decode("ascii")
    safe_download_name = esc(f"{source_name}_analysis.pdf")
    st.markdown(
        f'<a class="pdf-download" download="{safe_download_name}" '
        f'href="data:application/pdf;base64,{pdf_base64}">Download PDF report</a>',
        unsafe_allow_html=True,
    )

    overview_tab, results_tab, findings_tab = st.tabs(["Overview", "Test results", "Clinical findings"])

    with overview_tab:
        st.markdown('<div class="subheading">Patient information</div>', unsafe_allow_html=True)
        st.markdown(patient_grid(analysis.get("patient_info") or {}), unsafe_allow_html=True)
        st.markdown('<div class="subheading" style="margin-top:1.2rem">Summary</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="summary-card">{esc(analysis.get("summary"), "No summary was generated.")}</div>', unsafe_allow_html=True)

        abnormalities = analysis.get("abnormalities") or []
        st.markdown('<div class="subheading" style="margin-top:1.2rem">Important observations</div>', unsafe_allow_html=True)
        if abnormalities:
            for item in abnormalities:
                st.markdown(f'<div class="alert-card">{item_text(item)}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="good-card">No definite abnormality was identified from the available information.</div>', unsafe_allow_html=True)

        recommendations = analysis.get("recommendations") or []
        st.markdown('<div class="subheading" style="margin-top:1.2rem">Recommendations</div>', unsafe_allow_html=True)
        if recommendations:
            items = "".join(f'<li>{item_text(item)}</li>' for item in recommendations)
            st.markdown(f'<div class="section-card"><ul class="clean-list">{items}</ul></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-state">No specific recommendation was provided.</div>', unsafe_allow_html=True)

    with results_tab:
        st.markdown('<div class="subheading">Laboratory results</div>', unsafe_allow_html=True)
        st.markdown(results_table(analysis.get("results") or []), unsafe_allow_html=True)

    with findings_tab:
        st.markdown('<div class="subheading">Narrative findings</div>', unsafe_allow_html=True)
        st.markdown(findings_cards(analysis.get("findings") or []), unsafe_allow_html=True)
        warnings = analysis.get("warnings") or []
        if warnings:
            with st.expander("Items that may require verification"):
                for warning in warnings:
                    st.warning(str(warning))

    st.markdown(f'<div class="disclaimer">{esc(analysis.get("disclaimer"), "This automated analysis is informational and is not a medical diagnosis.")}</div>', unsafe_allow_html=True)

