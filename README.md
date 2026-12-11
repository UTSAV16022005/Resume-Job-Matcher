# Resume-Job Matcher

A Streamlit tool for comparing resume text with job criteria, inspecting supporting lines and skill gaps, and exporting a match report. It uses a local sentence-transformer model to estimate semantic similarity; the score is not a real ATS result or hiring recommendation.

## Features

- Reads text-based PDF, DOCX, and TXT resumes in memory (maximum 5 MB); uploaded resumes are never written to disk.
- Extracts likely job requirements from bullets, lines, and sentences; ignores common section headings, company introductions, salary, and benefits.
- Uses `sentence-transformers` with `all-MiniLM-L6-v2` embeddings, cosine similarity, and a configurable match threshold.
- Labels each requirement Matched, Partial, or Missing; Required requirements carry twice the weight of Preferred ones.
- Detects 170+ technical and soft skills using case-insensitive aliases and whole-token boundaries.
- Exports a requirement-by-requirement CSV report and includes two sample job descriptions.
- Runs model inference locally on CPU; no paid API or API key is used.

## How matching works

1. The parser extracts text from PDF, DOCX, or TXT bytes, removes bullet prefixes and excess whitespace, joins likely wrapped lines, and drops page-number/very-short noise.
2. The requirement extractor splits job-description lines at sentence and bullet boundaries, removes common non-requirement content, and tags explicit preferred/nice-to-have items as Preferred. Other extracted criteria default to Required.
3. The app embeds each requirement and each cleaned resume line with `all-MiniLM-L6-v2`, finds the highest cosine similarity for each requirement, and displays that resume line as its best evidence.
4. By default, similarity `>= 0.55` is Matched, `>= 0.40` is Partial, and lower values are Missing. Both thresholds can be adjusted in the sidebar. Labels themselves are shown with text as well as color.
5. The overall estimate assigns 1, 0.5, or 0 points to Matched, Partial, or Missing; Required criteria have weight 2 and Preferred criteria weight 1. The weighted result is shown as a percentage.
6. Skill gaps are based on a finite local catalogue and explicit aliases. Suggestions ask users to add only truthful evidence and recommend learning or projects for skills they do not yet have.

The score is an estimate based on text similarity, **not a real ATS result, hiring recommendation, or guarantee of qualification**. Always review the source line and the job criteria yourself.

## Setup (Windows PowerShell)

Python 3.10 or later is required. From the project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Activation is optional. These commands call the virtual environment directly, so they work when PowerShell's execution policy blocks `Activate.ps1` and do not depend on global Python or `PATH`. If `py` is not installed, create the environment with `python -m venv .venv` instead; continue using `.\.venv\Scripts\python.exe` for the commands below. If you prefer activation and your policy allows it, use `.\.venv\Scripts\Activate.ps1`.

## Run the app

From the project directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```


The first analysis downloads the public `all-MiniLM-L6-v2` model weights from Hugging Face; network access is needed for that first download. Subsequent inference runs on CPU and the model is cached for the Streamlit process.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The unit tests use a deterministic fake embedding model, so they do not download model weights. They cover parsing, requirement extraction, language-safe alias matching, thresholds, best-line selection, and weighted scoring.

## Try the samples

Start the app, choose either **Data analyst** or **Backend engineer** under Sample job description, click **Try sample**, then click **Analyze match**. The sample resume is fictional and the sample roles include both overlapping and intentionally missing criteria. Sample outputs are examples, not benchmark scores; actual semantic labels can differ slightly across model versions.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and set `app.py` as the entry point.
3. Use Python 3.10+ and install the dependencies from `requirements.txt` (Community Cloud does this automatically).
4. No secrets are required. The model weights are fetched on first start, so allow the deployment to access Hugging Face model files.

The model is loaded in CPU mode. First startup may take longer due to package installation and model download; check the deployment logs if the model cannot be fetched or if the available memory is insufficient.

## Limitations

- Image-only/scanned PDFs have no selectable text and are reported with a prompt to use a text-based file. OCR is not included.
- Text extraction and wrapped-line reconstruction are heuristic; complex columns, graphics, tables, unusual encodings, or highly formatted resumes may lose context.
- The model measures semantic similarity, not truth, seniority, recency, proficiency, or exact ATS rules. A high score is not a qualification decision.
- Requirement filtering and skill aliases are rule-based. The 170+ skill catalogue is intentionally finite and may miss domain-specific terms or ambiguous abbreviations.
- Similarity thresholds are defaults, not calibrated hiring cutoffs. The first run requires internet access to download model weights.

## Future work

Potential extensions include optional OCR for scanned resumes, user-editable skill catalogues, multilingual embeddings, richer requirement provenance, and calibration against role-specific expert-reviewed examples.
