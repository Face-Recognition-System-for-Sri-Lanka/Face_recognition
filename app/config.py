from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FR_", env_file=".env")

    model_name: str = "buffalo_l"          # InsightFace pack: RetinaFace/SCRFD + ArcFace R50
    use_gpu: bool = True                   # falls back to CPU automatically
    det_size: int = 640
    model_root: str = "~/.insightface"

    # Quality gate
    min_det_score: float = 0.60
    min_face_px: int = 80                  # min(width, height) of the face box
    max_yaw_deg: float = 35.0
    max_pitch_deg: float = 30.0
    min_blur_var: float = 40.0             # variance of Laplacian on face crop

    # Matching (cosine similarity of L2-normalised 512-d embeddings)
    match_threshold: float = 0.40          # calibrate with scripts/calibrate.py
    top_k: int = 5

    max_upload_mb: int = 10
    api_key: str = ""                      # set FR_API_KEY to require X-API-Key header


settings = Settings()
