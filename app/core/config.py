from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "FastAPI Face Compare"
    app_env: str = Field(default="dev", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    app_reload: bool = Field(default=False, alias="APP_RELOAD")
    app_workers: int = Field(default=1, alias="APP_WORKERS")
    app_log_level: str = Field(default="info", alias="APP_LOG_LEVEL")
    app_access_log: bool = Field(default=True, alias="APP_ACCESS_LOG")
    docs_url: str = Field(default="/docs", alias="DOCS_URL")
    redoc_url: str = Field(default="/redoc", alias="REDOC_URL")
    openapi_url: str = Field(default="/openapi.json", alias="OPENAPI_URL")
    face_verify_threshold: float = Field(default=0.5, alias="FACE_VERIFY_THRESHOLD")
    detector_name: str = "MTCNN-ONNX"
    embedder_name: str = "ArcFace"
    inference_runtime: str = "ONNXRuntime"
    cors_allow_origins: list[str] = ["*"]
    request_timeout_seconds: int = 15
    max_image_bytes: int = 8 * 1024 * 1024
    allow_image_url_inputs: bool = Field(default=False, alias="ALLOW_IMAGE_URL_INPUTS")
    enable_test_page: bool = Field(default=False, alias="ENABLE_TEST_PAGE")
    arcface_model_dir: Path = Field(default=BASE_DIR / "models", alias="ARCFACE_MODEL_DIR")
    arcface_model_name: str = Field(default="arcface.onnx", alias="ARCFACE_MODEL_NAME")
    arcface_model_url: str = Field(
        default="https://huggingface.co/garavv/arcface-onnx/resolve/main/arc.onnx?download=true",
        alias="ARCFACE_MODEL_URL",
    )
    mtcnn_min_face_size: int = Field(default=20, alias="MTCNN_MIN_FACE_SIZE")
    mtcnn_scale_factor: float = Field(default=0.709, alias="MTCNN_SCALE_FACTOR")
    mtcnn_threshold_stage1: float = Field(default=0.6, alias="MTCNN_THRESHOLD_STAGE1")
    mtcnn_threshold_stage2: float = Field(default=0.7, alias="MTCNN_THRESHOLD_STAGE2")
    mtcnn_threshold_stage3: float = Field(default=0.7, alias="MTCNN_THRESHOLD_STAGE3")
    onnx_provider: str = Field(default="CPUExecutionProvider", alias="ONNX_PROVIDER")

    @property
    def arcface_model_path(self) -> Path:
        return self.arcface_model_dir / self.arcface_model_name


@lru_cache
def get_settings() -> Settings:
    return Settings()
