from typing import Literal

from pydantic import BaseModel, Field


class FaceVerifyImageResult(BaseModel):
    detect_score: float = Field(..., description="Selected face detection confidence")
    bbox: list[int] = Field(..., description="Selected face bounding box [x1, y1, x2, y2]")
    aligned_face_base64: str | None = Field(default=None, description="Aligned face image in base64")


class FaceVerifyResponse(BaseModel):
    success: bool = True
    similarity: float
    same_person: bool
    threshold: float
    algorithm: dict
    image1: FaceVerifyImageResult
    image2: FaceVerifyImageResult
    error: str | None = None


class VerifyPayload(BaseModel):
    image1: str = Field(..., description="Base64 string, data URL, or image URL")
    image2: str = Field(..., description="Base64 string, data URL, or image URL")
    return_face_image: bool = Field(default=False, description="Whether to return aligned face image as base64")
    threshold: float | None = Field(default=None, description="Optional similarity threshold override for this request")


class ImageSourceMeta(BaseModel):
    source_type: Literal["upload", "base64", "url"]
    content_type: str | None = None
