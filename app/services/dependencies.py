from functools import lru_cache

from app.services.face_aligner import FaceAligner
from app.services.face_detector import MtcnnFaceDetector
from app.services.face_embedder import ArcFaceEmbedder
from app.services.face_verification import FaceVerificationService
from app.services.image_loader import ImageLoader


@lru_cache
def get_face_verification_service() -> FaceVerificationService:
    return FaceVerificationService(
        image_loader=ImageLoader(),
        detector=MtcnnFaceDetector(),
        aligner=FaceAligner(),
        embedder=ArcFaceEmbedder(),
    )
