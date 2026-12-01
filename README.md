# CareSphere report analysis backend

## Free no-card deployment: Streamlit Community Cloud

This is the supported free deployment path. It hosts the analyzer interface
online and can later be opened inside CareSphere. It does not expose the FastAPI
endpoint; use the Streamlit URL as the Report Analysis module destination.

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Create an app from `mrym-00/caresphere-report-api`, branch `main`, with
   `streamlit_app.py` as the main file. Select Python 3.11.
3. In Advanced settings, add this secret without committing it to GitHub:

   ```toml
   GROQ_API_KEY = "your-real-key"
   GROQ_MODEL = "openai/gpt-oss-20b"
   OCR_PSM = "11"
   ```

4. Deploy, then test one image and one PDF. Uploaded reports are written only to
   temporary app storage and deleted after each analysis. Extracted content is
   sent to Groq for the analysis step.

Community Cloud is free community hosting, not an uptime-guaranteed production
service. It can sleep, rebuild, or throttle. The cloud deployment uses lightweight
Tesseract OCR so it can operate within Community Cloud's memory limit; validate
OCR accuracy against representative medical reports.

Standalone deployment copy of the FYP OCR pipeline. The original FYP OCR folder is unchanged.
Streamlit, patient documents, generated results, the virtual environment, and the
original `.env` are not included. FastAPI serves the existing processing service.

## Deploy on Render

1. Push this directory to your own private `caresphere-report-api` GitHub
   repository. Its default branch is `main`; it contains only the backend.
2. In Render, choose **New > Web Service** and connect your own repository.
   Select branch `main`, language **Docker**, and keep **Root Directory** blank.
   The Dockerfile path is `./Dockerfile`. Choose the **Free** compute plan.
   Leave the Docker command blank so the image's command is used. Set the health
   check path to `/health`. If you use Blueprint instead, select `render.yaml`.
   Do not enable paid resources.
   OCR memory use has not been verified on this plan. If the service runs out of
   memory, use another free hosting option or run locally instead of upgrading.
3. Enter `GROQ_API_KEY` in Render's secret environment settings. Set
   `REPORT_API_TOKEN` to a long random private test token. Set `CORS_ORIGINS`
   to the exact Flutter web URL(s), separated by commas. Set `GROQ_MODEL` to
   `openai/gpt-oss-20b`, `MAX_UPLOAD_MB` to `15`, and `OCR_DET_MAX_SIDE` to `768`.
   For native-only testing,
   use `http://localhost:8080`; native clients are not subject to browser CORS.
4. Deploy. Docker installs the Linux dependencies and downloads OCR weights
   during the build. It starts one Uvicorn worker, with one report processed at
   a time per service instance. No Groq key is required at build time.
5. Once Render reports healthy, open `https://YOUR-SERVICE.onrender.com/health`.
   The upload endpoint is
   `https://YOUR-SERVICE.onrender.com/api/v1/reports/analyze`.

Do not enable paid compute, paid workspace features, or paid usage overages.
If the account already has a payment method, set its available spending controls
to prevent usage overages before deploying. Render's free quota can be exhausted.
See https://render.com/docs/free for current limits.

### Free-tier memory experiment

Render uses `OCR_DET_MAX_SIDE=768`, CPU-only inference, one CPU thread, and
single-crop recognition/classification batches. The original detector default
of 960 remains available by changing `OCR_DET_MAX_SIDE`. Lower detector resolution
can lose small text: verify extraction against the original document.

Windows OCR-only measurements on a synthetic document were about 546 MiB peak
with the initial settings and 505 MiB with the smaller detector and batches.
These exclude API/LLM overhead and do not prove the service will fit in 512 MiB
on Linux. Deployment is experimental until a real request succeeds within that
limit. The local Docker engine currently returns HTTP 500, so Linux verification
has not completed.

Run the diagnostic with `python tools/benchmark_ocr.py --small-batches
--det-max-side 768` (`psutil` is needed only for this diagnostic). To use existing
weights without downloads, add `--model-cache PATH_TO_PADDLEOCR_WHL`.

Keep secrets in Render; do not add the original `.env` to Git or the container.
The Docker build uses an explicit allowlist of source files.

## Test the endpoint from PowerShell

Set `$env:REPORT_API_TOKEN` privately in your terminal, then run:

```powershell
curl.exe --fail-with-body `
  -H "Authorization: Bearer $env:REPORT_API_TOKEN" `
  -F 'file=@C:\path\to\report.pdf' `
  'https://YOUR-SERVICE.onrender.com/api/v1/reports/analyze'
```

Send images or PDFs as multipart field `file` (maximum 15 MiB). Append
`?include_evidence=true` to include OCR/layout evidence. Results are in `analysis`;
`readable_markdown` contains the readable report.

## CareSphere integration remaining

The Flutter report screen still needs its sample preview replaced with real
multipart uploads, API error/loading handling, result parsing, and persistence.
The backend returns narrative findings and contextual/string reference ranges,
so preserve these rather than forcing everything into numeric biomarkers.

`REPORT_API_TOKEN` provides access control for private backend testing. Do not
embed a shared secret in a distributed Flutter/web application. Before releasing
the app, replace this test authentication with verified user authentication
(for example, Firebase ID tokens) and add per-user usage limits. The Groq API key
always stays on the server. The service sends extracted report content to Groq.

## Local Docker test

Create `.env` from `.env.example` and fill in private values locally.

```powershell
docker build -t caresphere-report-analysis .
docker run --rm --env-file .env -p 8000:10000 caresphere-report-analysis
```

Then use `http://localhost:8000/health` and the local upload endpoint.
The Docker build requires internet access for Python packages and OCR weights.

## Verification

The existing pipeline tests plus HTTP upload/authentication tests can be run in
an environment with the backend packages and `httpx` installed:

```powershell
python -B -m unittest discover -s tests -v
```

Unit tests mock inference and do not establish OCR accuracy or live Groq access.
The Linux container build and a real report upload must also pass before the
deployment is treated as verified.
