"""FastAPI backend for Multimodal Document Intelligence System."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from src.multimodal_pipeline import MultimodalEngine

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "docs"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(title="Multimodal Document Intelligence System", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_ENGINE: MultimodalEngine | None = None


def get_engine() -> MultimodalEngine:
    global _ENGINE
    if _ENGINE is None:
        if not (PROC_DIR / "docs_index.json").exists():
            raise HTTPException(status_code=503, detail="Multimodal index not built yet.")
        _ENGINE = MultimodalEngine(PROC_DIR)
    return _ENGINE


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=400)
    top_k: int = Field(4, ge=1, le=10)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((TEMPLATES_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/metrics")
def get_metrics() -> Any:
    return json.loads((PROC_DIR / "metrics.json").read_text(encoding="utf-8"))


@app.get("/api/docs")
def get_docs() -> list[dict[str, Any]]:
    return get_engine().docs


@app.get("/api/doc/{doc_id}")
def get_doc_detail(doc_id: str) -> Any:
    safe_id = Path(doc_id).name
    p = PROC_DIR / "boxes" / f"{safe_id}.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/image/{category}/{filename}")
def get_image(category: str, filename: str) -> FileResponse:
    target = RAW_DIR / Path(category).name / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(target)


@app.post("/api/rag/ask")
def ask_rag(req: AskRequest) -> dict[str, Any]:
    return get_engine().ask(req.query, top_k=req.top_k)


@app.post("/api/analyze")
async def analyze_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    img = Image.open(io.BytesIO(content))
    return get_engine().analyze_upload(img, file.filename or "upload.png")
