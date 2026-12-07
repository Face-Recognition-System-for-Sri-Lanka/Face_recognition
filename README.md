# Face Recognition Service

FastAPI microservice: InsightFace `buffalo_l` (RetinaFace/SCRFD detection + ArcFace R50, 512-d L2-normalised embeddings, cosine matching).
Weights are for non-commercial research use only.

## Setup (Windows)
Use a **short venv path** (onnxruntime fails to load from very long paths):
```
py -3.11 -m venv C:\frvenv
C:\frvenv\Scripts\python -m pip install -r requirements.txt
C:\frvenv\Scripts\python -m uvicorn app.main:app --port 8001
```
First start downloads the model (~280 MB). For CUDA: uninstall `onnxruntime`, install `onnxruntime-gpu`. Settings via `FR_*` env vars (see `app/config.py`).

## Endpoints (multipart/form-data) — docs at `/docs`
| Endpoint | Purpose |
|---|---|
| `GET /health` | status, provider (CPU/CUDA), threshold |
| `POST /detect` | all faces: bbox, landmarks, pose, quality verdict |
| `POST /embed` | 512-d embedding of largest face (store in pgvector, `vector_cosine_ops`) |
| `POST /verify` | 1:1 compare `file_a`, `file_b` |
| `POST /gallery/enroll`, `POST /identify`, `DELETE /gallery` | in-memory 1:N for standalone testing |

Quality gate rejects (422): no face, low detection score, small face, head turned/tilted, blur.

## Calibrating the threshold
`python scripts/calibrate.py dataset/ --target-far 0.001` (folder per person) → EER, FAR/FRR table, threshold. Default 0.40 is a starting point.

## Tests
`C:\frvenv\Scripts\python -m pytest`
