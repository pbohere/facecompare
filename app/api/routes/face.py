from fastapi import APIRouter, Depends, Request

from app.schemas.face import FaceVerifyResponse
from app.services.dependencies import get_face_verification_service
from app.services.face_verification import FaceVerificationService


router = APIRouter(prefix="/api/v1/face", tags=["face"])


@router.post("/verify", response_model=FaceVerifyResponse)
async def verify_face(
    request: Request,
    service: FaceVerificationService = Depends(get_face_verification_service),
) -> FaceVerifyResponse:
    return await service.verify_request(request)
