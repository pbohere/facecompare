import cv2
import numpy as np

from app.core.exceptions import FaceCompareError


ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class FaceAligner:
    def align(self, image: np.ndarray, keypoints: np.ndarray, output_size: int = 112) -> np.ndarray:
        transform, _ = cv2.estimateAffinePartial2D(keypoints, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        if transform is None:
            raise FaceCompareError("Failed to align face", code="face_alignment_failed")
        aligned = cv2.warpAffine(image, transform, (output_size, output_size), borderValue=0.0)
        return aligned
