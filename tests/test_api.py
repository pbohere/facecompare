import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.dependencies import get_face_verification_service


def _png_base64(color: tuple[int, int, int]) -> str:
    buffer = BytesIO()
    Image.new("RGB", (12, 12), color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


class StubFaceVerificationService:
    async def verify_request(self, request):
        payload = await request.json()
        assert payload["image1"]
        assert payload["image2"]
        return {
            "success": True,
            "similarity": 0.912345,
            "same_person": True,
            "threshold": 0.5,
            "algorithm": {
                "detector": "stub-detector",
                "embedder": "stub-embedder",
                "runtime": "stub-runtime",
            },
            "image1": {
                "detect_score": 0.99,
                "bbox": [1, 2, 3, 4],
                "aligned_face_base64": None,
            },
            "image2": {
                "detect_score": 0.98,
                "bbox": [5, 6, 7, 8],
                "aligned_face_base64": None,
            },
            "error": None,
        }


def test_health_endpoint():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "threshold" in body
    assert body["algorithm"]["runtime"] == "ONNXRuntime"


def test_verify_endpoint_with_dependency_override():
    client = TestClient(app)
    app.dependency_overrides[get_face_verification_service] = lambda: StubFaceVerificationService()

    response = client.post(
        "/api/v1/face/verify",
        json={
            "image1": _png_base64((255, 0, 0)),
            "image2": _png_base64((0, 255, 0)),
            "return_face_image": False,
        },
    )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["same_person"] is True
    assert body["similarity"] == 0.912345


def test_internal_errors_do_not_leak_details():
    client = TestClient(app, raise_server_exceptions=False)

    class BrokenService:
        async def verify_request(self, request):
            raise RuntimeError("secret path should not leak")

    app.dependency_overrides[get_face_verification_service] = lambda: BrokenService()

    response = client.post(
        "/api/v1/face/verify",
        json={
            "image1": _png_base64((0, 0, 255)),
            "image2": _png_base64((255, 255, 0)),
        },
    )

    app.dependency_overrides.clear()

    assert response.status_code == 500
    assert response.json() == {
        "success": False,
        "error": {
            "code": "internal_server_error",
            "message": "Internal server error",
        },
    }
