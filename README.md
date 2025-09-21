# Automated Resume Relevance Check System

A Streamlit-only MVP to evaluate resume relevance against a Job Description (JD).

## Features
- Paste JD and upload resume (PDF/DOCX/TXT)
- Extract text via PyMuPDF (PDF), python-docx/docx2txt (DOCX), and plain text (TXT)
- Auto-parse JD for Required and Optional skills (comma/semicolon/bullets)
- Hard keyword matching
- Optional: semantic similarity using `sentence-transformers` (install separately)
- Relevance score, verdict, missing skills, and suggestions in a clean dashboard

## Requirements
- Python 3.9+
- See `requirements.txt`

## Installation
```bash
# Minimal, fast install (no heavy ML dependencies)
pip install -r requirements.txt
```

Optional: enable semantic similarity (downloads a model and installs PyTorch; may be large and take longer):
```bash
pip install sentence-transformers --timeout 600 --retries 5
```

## Run
```bash
streamlit run app.py
```

## Notes
- The first time you enable semantic similarity, a model (~80MB) may download automatically, and PyTorch will be installed.
- If DOCX parsing fails with `docx2txt`, the app falls back to `python-docx`.
- Score formula: 70% weight on required coverage, 30% on optional coverage. Semantic boost up to +10.

## Troubleshooting
- If PDFs produce empty text, ensure the PDF is not scanned; OCR is not part of this MVP.
- If `sentence-transformers` model fails to load (no internet), disable the semantic option or install it later when you have a stable connection.
