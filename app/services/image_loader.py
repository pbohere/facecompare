import base64
import ipaddress
import socket
from dataclasses import dataclass
from io import BytesIO
from urllib.parse import urlparse

import numpy as np
import requests
from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.config import get_settings
from app.core.exceptions import FaceCompareError


SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


@dataclass
class LoadedImage:
    image: np.ndarray
    source_type: str
    content_type: str | None


class ImageLoader:
    def __init__(self) -> None:
        self.settings = get_settings()

    async def load_upload(self, upload: UploadFile | None, field_name: str) -> LoadedImage:
        if upload is None:
            raise FaceCompareError(f"Missing upload field: {field_name}", code="missing_image")
        raw = await upload.read()
        return self._decode(raw, source_type="upload", content_type=upload.content_type)

    def load_text_value(self, value: str | None, field_name: str) -> LoadedImage:
        if not value:
            raise FaceCompareError(f"Missing image value: {field_name}", code="missing_image")
        if value.startswith("http://") or value.startswith("https://"):
            return self._load_from_url(value)
        return self._load_from_base64(value)

    def _load_from_url(self, url: str) -> LoadedImage:
        if not self.settings.allow_image_url_inputs:
            raise FaceCompareError(
                "Image URL input is disabled. Use file upload or base64 instead",
                code="image_url_disabled",
            )

        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise FaceCompareError("Invalid image URL", code="invalid_image_url")

        self._validate_remote_host(parsed.hostname)

        try:
            response = requests.get(url, timeout=self.settings.request_timeout_seconds, stream=True)
            response.raise_for_status()
            content_length = response.headers.get("content-length")
            if content_length and int(content_length) > self.settings.max_image_bytes:
                raise FaceCompareError("Image payload exceeds size limit", code="image_too_large")

            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > self.settings.max_image_bytes:
                    raise FaceCompareError("Image payload exceeds size limit", code="image_too_large")
                chunks.append(chunk)
        except requests.RequestException as exc:
            raise FaceCompareError(f"Failed to download image URL: {exc}", code="invalid_image_url") from exc
        finally:
            if "response" in locals():
                response.close()

        return self._decode(
            b"".join(chunks),
            source_type="url",
            content_type=response.headers.get("content-type") if "response" in locals() else None,
        )

    def _load_from_base64(self, value: str) -> LoadedImage:
        payload = value
        content_type = None
        if value.startswith("data:image/"):
            header, payload = value.split(",", 1)
            content_type = header.split(";")[0].replace("data:", "")
        try:
            raw = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise FaceCompareError("Invalid base64 image payload", code="invalid_base64") from exc
        return self._decode(raw, source_type="base64", content_type=content_type)

    def _decode(self, raw: bytes, source_type: str, content_type: str | None) -> LoadedImage:
        if not raw:
            raise FaceCompareError("Image payload is empty", code="empty_image")
        if len(raw) > self.settings.max_image_bytes:
            raise FaceCompareError("Image payload exceeds size limit", code="image_too_large")
        try:
            pil_image = Image.open(BytesIO(raw))
        except UnidentifiedImageError as exc:
            raise FaceCompareError("Invalid image file", code="invalid_image") from exc
        image_format = pil_image.format or ""
        if image_format.upper() not in SUPPORTED_IMAGE_FORMATS:
            raise FaceCompareError(
                "Unsupported image format. Supported: jpg, jpeg, png, webp",
                code="unsupported_image_format",
            )
        return LoadedImage(
            image=np.asarray(pil_image.convert("RGB")),
            source_type=source_type,
            content_type=content_type or image_format.lower(),
        )

    @staticmethod
    def _validate_remote_host(hostname: str) -> None:
        try:
            resolved = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
        except socket.gaierror as exc:
            raise FaceCompareError("Failed to resolve image URL host", code="invalid_image_url") from exc

        for _, _, _, _, sockaddr in resolved:
            raw_ip = sockaddr[0]
            try:
                ip = ipaddress.ip_address(raw_ip)
            except ValueError:
                continue
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                raise FaceCompareError("Image URL host is not allowed", code="invalid_image_url")
