# Multimodal Document Intelligence System

> Roadmap #48 (Portfolio-Level 20–40 LPA, Priority 5/5) — End-to-end Multimodal Document AI combining **CV layout features**, **RapidOCR** text extraction, **TF-IDF + Visual Fusion classification**, **Document RAG Q&A**, and a **Three.js 3D Multimodal Space** over **165 real scanned documents** from Kaggle (`ritvik1909/document-classification-dataset`).

## Quickstart
```bash
pip install -r requirements.txt
python scripts/fetch_data.py
python -m src.multimodal_pipeline
uvicorn app:app --host 127.0.0.1 --port 8006
```

## Run Tests
```bash
python -m pytest -v
```
