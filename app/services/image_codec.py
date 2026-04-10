import base64
from io import BytesIO

import numpy as np
from PIL import Image


def image_to_base64(image: np.ndarray, format_name: str = "PNG") -> str:
    buffer = BytesIO()
    Image.fromarray(image.astype("uint8")).save(buffer, format=format_name)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
