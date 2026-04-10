from pathlib import Path
from threading import Lock
from urllib.request import urlretrieve

import numpy as np
import onnxruntime as ort

from app.core.config import get_settings
from app.core.exceptions import FaceCompareError


MODEL_INIT_LOCK = Lock()


class ArcFaceEmbedder:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.model_path = self._ensure_model()
        providers = [self.settings.onnx_provider]
        available_providers = ort.get_available_providers()
        if self.settings.onnx_provider not in available_providers:
            providers = [available_providers[0]]
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_layout = "NHWC" if input_shape[-1] == 3 else "NCHW"

    def get_metadata(self) -> dict:
        return {
            "detector": self.settings.detector_name,
            "embedder": self.settings.embedder_name,
            "runtime": self.settings.inference_runtime,
            "model_path": str(self.model_path),
            "provider": self.session.get_providers()[0],
        }

    def embed(self, aligned_face: np.ndarray) -> np.ndarray:
        if aligned_face.shape[:2] != (112, 112):
            raise FaceCompareError("Aligned face must be 112x112", code="invalid_aligned_face")
        image = aligned_face.astype(np.float32)
        image = (image - 127.5) / 128.0
        if self.input_layout == "NHWC":
            input_tensor = np.expand_dims(image, axis=0)
        else:
            input_tensor = np.expand_dims(np.transpose(image, (2, 0, 1)), axis=0)
        output = self.session.run([self.output_name], {self.input_name: input_tensor})[0][0]
        norm = np.linalg.norm(output)
        if norm == 0:
            raise FaceCompareError("Embedding norm is zero", code="invalid_embedding")
        return output / norm

    def _ensure_model(self) -> Path:
        model_path = self.settings.arcface_model_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with MODEL_INIT_LOCK:
            if model_path.exists() and model_path.stat().st_size > 0:
                return model_path
            temp_path = model_path.with_suffix(f"{model_path.suffix}.tmp")
            try:
                urlretrieve(self.settings.arcface_model_url, temp_path)
                temp_path.replace(model_path)
            except Exception as exc:
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)
                raise FaceCompareError(
                    f"Failed to download ArcFace ONNX model: {exc}",
                    status_code=500,
                    code="model_download_failed",
                ) from exc
        return model_path
