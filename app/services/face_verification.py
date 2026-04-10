import anyio
import numpy as np
from fastapi import Request, UploadFile
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.core.config import get_settings
from app.core.exceptions import FaceCompareError
from app.schemas.face import FaceVerifyImageResult, FaceVerifyResponse, VerifyPayload
from app.services.face_aligner import FaceAligner
from app.services.face_detector import MtcnnFaceDetector
from app.services.face_embedder import ArcFaceEmbedder
from app.services.image_loader import ImageLoader, LoadedImage


class FaceVerificationService:
    def __init__(
        self,
        image_loader: ImageLoader,
        detector: MtcnnFaceDetector,
        aligner: FaceAligner,
        embedder: ArcFaceEmbedder,
    ) -> None:
        self.settings = get_settings()
        self.image_loader = image_loader
        self.detector = detector
        self.aligner = aligner
        self.embedder = embedder

    async def verify_request(self, request: Request) -> FaceVerifyResponse:
        image1, image2, return_face_image, threshold = await self._parse_request_images(request)
        result1, result2 = await anyio.to_thread.run_sync(
            self._process_pair,
            image1,
            image2,
            return_face_image,
        )
        similarity = float(np.dot(result1["embedding"], result2["embedding"]))
        effective_threshold = threshold if threshold is not None else self.settings.face_verify_threshold
        return FaceVerifyResponse(
            success=True,
            similarity=round(similarity, 6),
            same_person=similarity >= effective_threshold,
            threshold=effective_threshold,
            algorithm=self.embedder.get_metadata(),
            image1=FaceVerifyImageResult(
                detect_score=round(result1["detect_score"], 6),
                bbox=result1["bbox"],
                aligned_face_base64=result1["aligned_face_base64"],
            ),
            image2=FaceVerifyImageResult(
                detect_score=round(result2["detect_score"], 6),
                bbox=result2["bbox"],
                aligned_face_base64=result2["aligned_face_base64"],
            ),
            error=None,
        )

    async def _parse_request_images(self, request: Request) -> tuple[LoadedImage, LoadedImage, bool, float | None]:
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("application/json"):
            payload = VerifyPayload.model_validate(await request.json())
            return (
                await anyio.to_thread.run_sync(self.image_loader.load_text_value, payload.image1, "image1"),
                await anyio.to_thread.run_sync(self.image_loader.load_text_value, payload.image2, "image2"),
                payload.return_face_image,
                payload.threshold,
            )
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            file1 = form.get("file1")
            file2 = form.get("file2")
            return_face_image = str(form.get("return_face_image", "false")).lower() in {"1", "true", "yes", "on"}
            threshold = self._parse_threshold(form.get("threshold"))
            if isinstance(file1, (UploadFile, StarletteUploadFile)) and isinstance(
                file2, (UploadFile, StarletteUploadFile)
            ):
                return (
                    await self.image_loader.load_upload(file1, "file1"),
                    await self.image_loader.load_upload(file2, "file2"),
                    return_face_image,
                    threshold,
                )
            return (
                await anyio.to_thread.run_sync(self.image_loader.load_text_value, form.get("image1"), "image1"),
                await anyio.to_thread.run_sync(self.image_loader.load_text_value, form.get("image2"), "image2"),
                return_face_image,
                threshold,
            )
        raise FaceCompareError(
            "Unsupported content type. Use application/json or multipart/form-data",
            code="unsupported_content_type",
        )

    @staticmethod
    def _parse_threshold(value: object) -> float | None:
        if value in (None, ""):
            return None
        try:
            threshold = float(value)
        except (TypeError, ValueError) as exc:
            raise FaceCompareError("Invalid threshold value", code="invalid_threshold") from exc
        if threshold < -1 or threshold > 1:
            raise FaceCompareError("Threshold must be between -1 and 1", code="invalid_threshold")
        return threshold

    def _process_image(self, loaded_image: LoadedImage, return_face_image: bool) -> dict:
        from app.services.image_codec import image_to_base64

        detection = self.detector.detect_largest_face(loaded_image.image)
        aligned = self.aligner.align(loaded_image.image, detection.keypoints)
        embedding = self.embedder.embed(aligned)
        return {
            "embedding": embedding,
            "detect_score": detection.score,
            "bbox": detection.bbox,
            "aligned_face_base64": image_to_base64(aligned) if return_face_image else None,
        }

    def _process_pair(self, image1: LoadedImage, image2: LoadedImage, return_face_image: bool) -> tuple[dict, dict]:
        return (
            self._process_image(image1, return_face_image),
            self._process_image(image2, return_face_image),
        )
