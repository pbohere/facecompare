from fastapi import APIRouter

from app.core.config import get_settings


router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "threshold": settings.face_verify_threshold,
        "algorithm": {
            "detector": settings.detector_name,
            "embedder": settings.embedder_name,
            "runtime": settings.inference_runtime,
        },
    }
