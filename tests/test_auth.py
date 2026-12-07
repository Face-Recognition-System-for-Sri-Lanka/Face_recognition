from fastapi.testclient import TestClient

from app.config import settings
from app.main import app, _thr


def test_threshold_zero_means_default():
    assert _thr(0) == settings.match_threshold
    assert _thr(None) == settings.match_threshold
    assert _thr(0.5) == 0.5


def test_api_key_enforced(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "secret")
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/detect", files={"file": ("a.png", b"x")}).status_code == 401
        r = c.post("/detect", files={"file": ("a.png", b"x")}, headers={"X-API-Key": "secret"})
        assert r.status_code == 422
