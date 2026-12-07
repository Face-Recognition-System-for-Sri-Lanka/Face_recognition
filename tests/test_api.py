import numpy as np
import cv2
from fastapi.testclient import TestClient

from app.main import app


def _png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def test_health_and_blank_image():
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok"
        blank = _png(np.full((300, 300, 3), 127, np.uint8))
        r = c.post("/detect", files={"file": ("a.png", blank, "image/png")})
        assert r.status_code == 200 and r.json()["count"] == 0
        r = c.post("/embed", files={"file": ("a.png", blank, "image/png")})
        assert r.status_code == 422


def test_bad_file():
    with TestClient(app) as c:
        r = c.post("/detect", files={"file": ("a.txt", b"nope", "text/plain")})
        assert r.status_code == 422
