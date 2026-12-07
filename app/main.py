from __future__ import annotations

from contextlib import asynccontextmanager

import hmac

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

from .config import settings
from .engine import FaceEngine, FaceError, cosine, decode_image
from .gallery import Gallery

engine = FaceEngine()
gallery = Gallery()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load()
    yield


def require_api_key(x_api_key: str | None = Header(None)):
    """Shared secret between backend and this service (disabled if FR_API_KEY is empty)."""
    key = settings.api_key
    if key and not (x_api_key and hmac.compare_digest(x_api_key, key)):
        raise HTTPException(401, "Invalid or missing X-API-Key")


def _thr(value: float | None) -> float:
    """None or <=0 (Swagger default) means: use the configured threshold."""
    return settings.match_threshold if value is None or value <= 0 else value


app = FastAPI(title="Face Recognition Service", version="1.0.0", lifespan=lifespan)


async def _read(file: UploadFile):
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    try:
        return decode_image(data)
    except FaceError as e:
        raise HTTPException(422, str(e))


def _face(img, enforce_quality=True):
    try:
        return engine.primary_face(img, enforce_quality)
    except FaceError as e:
        raise HTTPException(422, str(e))


@app.get("/health")
def health():
    return {"status": "ok" if engine.ready else "loading", "model": settings.model_name,
            "provider": engine.provider, "gallery_size": len(gallery),
            "threshold": settings.match_threshold}


@app.post("/detect", dependencies=[Depends(require_api_key)])
async def detect(file: UploadFile = File(...)):
    """Detect all faces; returns boxes, landmarks, pose and quality verdict."""
    img = await _read(file)
    faces = engine.analyse(img)
    return {"count": len(faces), "faces": [
        {"bbox": f.bbox, "det_score": f.det_score, "landmarks": f.landmarks, "pose": f.pose,
         "quality_ok": f.quality_ok, "quality_issues": f.quality_issues} for f in faces]}


@app.post("/embed", dependencies=[Depends(require_api_key)])
async def embed(file: UploadFile = File(...), enforce_quality: bool = Form(True)):
    """512-d L2-normalised ArcFace embedding of the largest face (for pgvector storage)."""
    f = _face(await _read(file), enforce_quality)
    return {"embedding": f.embedding.tolist(), "dim": len(f.embedding), "bbox": f.bbox,
            "det_score": f.det_score, "quality_ok": f.quality_ok,
            "quality_issues": f.quality_issues}


@app.post("/verify", dependencies=[Depends(require_api_key)])
async def verify(file_a: UploadFile = File(...), file_b: UploadFile = File(...),
                 threshold: float | None = Form(None)):
    """1:1 comparison of two photos."""
    a = _face(await _read(file_a))
    b = _face(await _read(file_b))
    thr = _thr(threshold)
    score = cosine(a.embedding, b.embedding)
    return {"similarity": round(score, 4), "threshold": thr, "match": score >= thr}


@app.post("/gallery/enroll", dependencies=[Depends(require_api_key)])
async def enroll(person_id: str = Form(...), file: UploadFile = File(...)):
    """Add a person to the in-memory test gallery."""
    f = _face(await _read(file))
    gallery.add(person_id, f.embedding)
    return {"person_id": person_id, "gallery_size": len(gallery)}


@app.delete("/gallery", dependencies=[Depends(require_api_key)])
def clear_gallery():
    gallery.clear()
    return {"gallery_size": 0}


@app.post("/identify", dependencies=[Depends(require_api_key)])
async def identify(file: UploadFile = File(...), top_k: int | None = Form(None),
                   threshold: float | None = Form(None)):
    """1:N search against the in-memory test gallery."""
    f = _face(await _read(file))
    thr = _thr(threshold)
    hits = gallery.search(f.embedding, top_k or settings.top_k)
    candidates = [{"person_id": pid, "similarity": round(s, 4),
                   "confidence_pct": round(max(0.0, min(1.0, s)) * 100, 1),
                   "match": s >= thr} for pid, s in hits]
    return {"threshold": thr, "matched": any(c["match"] for c in candidates),
            "candidates": candidates}
