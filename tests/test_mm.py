"""Tests for Multimodal Document Intelligence System."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app import app


def test_health() -> None:
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200


def test_multimodal_endpoints_when_built() -> None:
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (proc_dir / "docs_index.json").exists():
        return

    client = TestClient(app)
    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert m.json()["total_documents"] == 165

    rag = client.post("/api/rag/ask", json={"query": "nicotine study", "top_k": 3})
    assert rag.status_code == 200
    assert len(rag.json()["hits"]) == 3

    img = Image.new("RGB", (400, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 30), "From: alice@example.com", fill="black")
    draw.text((20, 70), "Subject: Quarterly Budget", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    up = client.post("/api/analyze", files={"file": ("email.png", buf, "image/png")})
    assert up.status_code == 200
    assert up.json()["category"] in {"email", "resume", "scientific_publication"}
