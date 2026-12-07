"""Face engine: detection (RetinaFace/SCRFD), alignment and ArcFace 512-d embeddings."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import settings


class FaceError(Exception):
    """Raised for user-facing image problems (maps to HTTP 422)."""


@dataclass
class FaceResult:
    bbox: list[float]
    det_score: float
    landmarks: list[list[float]]
    embedding: np.ndarray
    pose: dict[str, float]
    quality_ok: bool
    quality_issues: list[str] = field(default_factory=list)


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise FaceError("Could not decode image (unsupported or corrupt file)")
    return img


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b))


class FaceEngine:
    def __init__(self) -> None:
        self._app = None
        self.provider = "unloaded"

    def load(self) -> None:
        from insightface.app import FaceAnalysis
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if settings.use_gpu and "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")
        self._app = FaceAnalysis(
            name=settings.model_name, root=settings.model_root, providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        self._app.prepare(ctx_id=0 if providers[0].startswith("CUDA") else -1,
                          det_size=(settings.det_size, settings.det_size))
        self.provider = providers[0]

    @property
    def ready(self) -> bool:
        return self._app is not None

    # ---- quality -------------------------------------------------------
    @staticmethod
    def _pose(face) -> dict[str, float]:
        """Approximate yaw/pitch from the 5 landmarks (eyes, nose, mouth corners)."""
        le, re, nose, ml, mr = face.kps
        eye_mid = (le + re) / 2
        mouth_mid = (ml + mr) / 2
        eye_dist = np.linalg.norm(re - le) + 1e-6
        yaw = float(np.degrees(np.arctan((nose[0] - eye_mid[0]) / eye_dist * 1.2)))
        face_h = np.linalg.norm(mouth_mid - eye_mid) + 1e-6
        # nose sits ~55% of the way from eyes to mouth for a frontal face
        pitch = float(np.degrees(np.arctan(((nose[1] - eye_mid[1]) / face_h - 0.55) * 1.5)))
        return {"yaw": round(yaw, 1), "pitch": round(pitch, 1)}

    @staticmethod
    def _check_quality(img: np.ndarray, face, pose: dict[str, float]) -> list[str]:
        issues = []
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        w, h = x2 - x1, y2 - y1
        if float(face.det_score) < settings.min_det_score:
            issues.append("low_detection_confidence")
        if min(w, h) < settings.min_face_px:
            issues.append("face_too_small")
        if abs(pose["yaw"]) > settings.max_yaw_deg:
            issues.append("head_turned")
        if abs(pose["pitch"]) > settings.max_pitch_deg:
            issues.append("head_tilted")
        crop = img[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
        if crop.size:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(gray, cv2.CV_64F).var() < settings.min_blur_var:
                issues.append("image_blurry")
        return issues

    # ---- public API ----------------------------------------------------
    def analyse(self, img: np.ndarray) -> list[FaceResult]:
        if not self.ready:
            raise RuntimeError("Model not loaded")
        faces = self._app.get(img)
        out = []
        for f in faces:
            pose = self._pose(f)
            issues = self._check_quality(img, f, pose)
            out.append(FaceResult(
                bbox=[round(float(v), 1) for v in f.bbox],
                det_score=round(float(f.det_score), 4),
                landmarks=[[round(float(p), 1) for p in pt] for pt in f.kps],
                embedding=f.normed_embedding.astype(np.float32),
                pose=pose, quality_ok=not issues, quality_issues=issues,
            ))
        # largest face first
        out.sort(key=lambda r: (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1]), reverse=True)
        return out

    def primary_face(self, img: np.ndarray, enforce_quality: bool = True) -> FaceResult:
        faces = self.analyse(img)
        if not faces:
            raise FaceError("No face detected")
        face = faces[0]
        if enforce_quality and not face.quality_ok:
            raise FaceError("Image quality too low: " + ", ".join(face.quality_issues))
        return face
