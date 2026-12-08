"""Multimodal (CV + RapidOCR + NLP + RAG) pipeline over real RVL-CDIP documents."""

from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, normalize

_OCR: RapidOCR | None = None


def get_ocr() -> RapidOCR:
    global _OCR
    if _OCR is None:
        _OCR = RapidOCR()
    return _OCR


def extract_visual_and_ocr(img: Image.Image) -> dict[str, Any]:
    """Extract CV layout features + RapidOCR text & bounding boxes from an image."""
    rgb = img.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    h, w = gray.shape

    ink_density = float((gray < 200.0).mean())
    top_ink = float((gray[: h // 3, :] < 200.0).mean())
    bot_ink = float((gray[2 * h // 3 :, :] < 200.0).mean())
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()

    scale_factor = 1.0
    ocr_img = rgb
    if w > 1000:
        scale_factor = w / 1000.0
        ocr_img = rgb.resize((1000, max(1, int(round(h / scale_factor)))), Image.Resampling.BILINEAR)

    res, _ = get_ocr()(np.asarray(ocr_img))
    boxes = []
    texts = []
    confs = []
    if res:
        for poly, txt, conf in res:
            pts = [[int(round(p[0] * scale_factor)), int(round(p[1] * scale_factor))] for p in poly]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            boxes.append(
                {
                    "polygon": pts,
                    "bbox": [min(xs), min(ys), max(xs), max(ys)],
                    "text": str(txt).strip(),
                    "confidence": round(float(conf), 4),
                }
            )
            texts.append(str(txt).strip())
            confs.append(float(conf))

    full_text = " ".join(texts)
    return {
        "width": int(w),
        "height": int(h),
        "visual": {
            "ink_density": round(ink_density, 4),
            "top_bot_ratio": round(top_ink / max(bot_ink, 1e-4), 3),
            "edge_hv_ratio": round(float(gx / max(gy, 1e-4)), 3),
            "aspect_ratio": round(w / max(h, 1), 3),
        },
        "num_boxes": len(boxes),
        "word_count": len(full_text.split()),
        "mean_ocr_conf": round(float(np.mean(confs)) if confs else 0.0, 4),
        "text": full_text,
        "boxes": boxes,
    }


def build_multimodal_corpus(project_root: Path) -> dict[str, Any]:
    raw_dir = project_root / "data" / "raw" / "docs"
    proc_dir = project_root / "data" / "processed"
    boxes_dir = proc_dir / "boxes"
    proc_dir.mkdir(parents=True, exist_ok=True)
    boxes_dir.mkdir(parents=True, exist_ok=True)

    docs = []
    for cat_dir in sorted(raw_dir.iterdir()):
        if not cat_dir.is_dir():
            continue
        category = cat_dir.name
        for img_path in sorted(cat_dir.rglob("*")):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                continue
            doc_id = f"{category}__{img_path.stem}"
            cache_file = boxes_dir / f"{doc_id}.json"
            if cache_file.exists():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                cached.pop("boxes", None)
                docs.append(cached)
                continue

            with Image.open(img_path) as im:
                feats = extract_visual_and_ocr(im)
            rel_path = str(img_path.relative_to(raw_dir)).replace("\\", "/")
            doc_meta = {
                "doc_id": doc_id,
                "category": category,
                "rel_path": rel_path,
                "width": feats["width"],
                "height": feats["height"],
                "visual": feats["visual"],
                "num_boxes": feats["num_boxes"],
                "word_count": feats["word_count"],
                "mean_ocr_conf": feats["mean_ocr_conf"],
                "text": feats["text"],
            }
            docs.append(doc_meta)
            cache_file.write_text(
                json.dumps({**doc_meta, "boxes": feats["boxes"]}, ensure_ascii=False),
                encoding="utf-8",
            )

    texts = [d["text"] or d["category"] for d in docs]
    y = np.array([d["category"] for d in docs])

    vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    tfidf = vec.fit_transform(texts)

    vis_mat = np.array(
        [
            [
                d["visual"]["ink_density"],
                d["visual"]["top_bot_ratio"],
                d["visual"]["edge_hv_ratio"],
                d["num_boxes"],
                d["word_count"],
            ]
            for d in docs
        ],
        dtype=np.float32,
    )
    scaler = StandardScaler()
    vis_scaled = scaler.fit_transform(vis_mat)

    X_fused = sparse.hstack([tfidf, sparse.csr_matrix(vis_scaled * 0.25)])
    clf = LogisticRegression(max_iter=1000, random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = cross_val_predict(clf, X_fused, y, cv=skf)
    cv_acc = float(accuracy_score(y, cv_preds))
    clf.fit(X_fused, y)

    svd = TruncatedSVD(n_components=16, random_state=42)
    dense = normalize(svd.fit_transform(tfidf), norm="l2").astype(np.float32)

    for idx, d in enumerate(docs):
        d["predicted_category"] = str(cv_preds[idx])
        x = (min(d["visual"]["ink_density"], 0.35) / 0.35 - 0.5) * 4.5
        yy = (min(d["num_boxes"], 90) / 90 - 0.5) * 4.2
        z = float(np.clip(dense[idx, 0] * 5.0, -2.5, 2.5))
        d["xyz"] = [round(x, 4), round(yy, 4), round(z, 4)]

    sparse.save_npz(proc_dir / "tfidf_matrix.npz", tfidf)
    np.save(proc_dir / "dense_svd.npy", dense)
    with (proc_dir / "mm_models.pkl").open("wb") as f:
        pickle.dump({"vectorizer": vec, "scaler": scaler, "classifier": clf, "svd": svd}, f)

    (proc_dir / "docs_index.json").write_text(json.dumps(docs, indent=2, ensure_ascii=False), encoding="utf-8")

    cat_counts = Counter(y.tolist())
    metrics = {
        "total_documents": len(docs),
        "categories": dict(cat_counts),
        "cv_accuracy_5fold": round(cv_acc, 4),
        "total_ocr_boxes": sum(d["num_boxes"] for d in docs),
        "mean_ocr_conf": round(float(np.mean([d["mean_ocr_conf"] for d in docs])), 4),
        "avg_boxes_per_doc": round(float(np.mean([d["num_boxes"] for d in docs])), 1),
    }
    (proc_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class MultimodalEngine:
    """Serves multimodal classification, live document upload, and RAG Q&A."""

    def __init__(self, proc_dir: Path) -> None:
        self.docs: list[dict[str, Any]] = json.loads((proc_dir / "docs_index.json").read_text(encoding="utf-8"))
        self.tfidf = sparse.load_npz(proc_dir / "tfidf_matrix.npz")
        self.dense = np.load(proc_dir / "dense_svd.npy")
        with (proc_dir / "mm_models.pkl").open("rb") as f:
            b = pickle.load(f)
        self.vec = b["vectorizer"]
        self.scaler = b["scaler"]
        self.clf = b["classifier"]
        self.svd = b["svd"]

    def ask(self, query: str, top_k: int = 4) -> dict[str, Any]:
        q_tfidf = self.vec.transform([query])
        q_dense = normalize(self.svd.transform(q_tfidf), norm="l2").astype(np.float32)
        lex = cosine_similarity(q_tfidf, self.tfidf).ravel()
        sem = (self.dense @ q_dense.T).ravel()
        score = 0.65 * lex + 0.35 * sem
        top_idx = np.argpartition(score, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(score[top_idx])[::-1]]

        hits = [{**self.docs[int(i)], "score": round(float(score[int(i)]), 4)} for i in top_idx]
        answer = (
            f"Top multimodal match: **{hits[0]['doc_id']}** (`{hits[0]['category']}`, score {hits[0]['score']:.3f}). "
            f"OCR excerpt: \"{hits[0]['text'][:260]}...\""
            if hits
            else "No matching documents found."
        )
        return {"query": query, "answer": answer, "hits": hits}

    def analyze_upload(self, img: Image.Image, filename: str) -> dict[str, Any]:
        feats = extract_visual_and_ocr(img)
        t_vec = self.vec.transform([feats["text"] or "document"])
        v_mat = np.array(
            [
                [
                    feats["visual"]["ink_density"],
                    feats["visual"]["top_bot_ratio"],
                    feats["visual"]["edge_hv_ratio"],
                    feats["num_boxes"],
                    feats["word_count"],
                ]
            ],
            dtype=np.float32,
        )
        v_scaled = self.scaler.transform(v_mat)
        x_fused = sparse.hstack([t_vec, sparse.csr_matrix(v_scaled * 0.25)])
        probs = self.clf.predict_proba(x_fused)[0]
        pred_idx = int(np.argmax(probs))
        return {
            "doc_id": f"upload__{filename}",
            "category": str(self.clf.classes_[pred_idx]),
            "confidence": round(float(probs[pred_idx]), 4),
            "class_probs": {str(c): round(float(p), 4) for c, p in zip(self.clf.classes_, probs)},
            **feats,
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(build_multimodal_corpus(root), indent=2))
