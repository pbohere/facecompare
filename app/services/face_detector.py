from dataclasses import dataclass
from importlib.resources import as_file, files

import numpy as np
import onnxruntime as ort

from app.core.config import get_settings
from app.core.exceptions import FaceCompareError


@dataclass
class DetectionResult:
    bbox: list[int]
    score: float
    keypoints: np.ndarray


@dataclass
class StageStatus:
    dy: np.ndarray | None = None
    edy: np.ndarray | None = None
    dx: np.ndarray | None = None
    edx: np.ndarray | None = None
    y: np.ndarray | None = None
    ey: np.ndarray | None = None
    x: np.ndarray | None = None
    ex: np.ndarray | None = None
    tmpw: np.ndarray | None = None
    tmph: np.ndarray | None = None
    width: int = 0
    height: int = 0

    def update(self, pad_result: tuple[np.ndarray, ...]) -> None:
        (
            self.dy,
            self.edy,
            self.dx,
            self.edx,
            self.y,
            self.ey,
            self.x,
            self.ex,
            self.tmpw,
            self.tmph,
        ) = pad_result


class MtcnnFaceDetector:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.providers = self._resolve_providers()
        self.thresholds = [
            self.settings.mtcnn_threshold_stage1,
            self.settings.mtcnn_threshold_stage2,
            self.settings.mtcnn_threshold_stage3,
        ]
        self.min_face_size = self.settings.mtcnn_min_face_size
        self.scale_factor = self.settings.mtcnn_scale_factor
        self.pnet_session = self._create_session("pnet.onnx")
        self.rnet_session = self._create_session("rnet.onnx")
        self.onet_session = self._create_session("onet.onnx")
        self.pnet_input_name = self.pnet_session.get_inputs()[0].name
        self.rnet_input_name = self.rnet_session.get_inputs()[0].name
        self.onet_input_name = self.onet_session.get_inputs()[0].name

    def detect_largest_face(self, image: np.ndarray) -> DetectionResult:
        faces = self.detect_faces(image)
        if not faces:
            raise FaceCompareError("No face detected in image", code="face_not_found")

        def area(face: dict) -> int:
            _, _, width, height = face["box"]
            return max(width, 0) * max(height, 0)

        selected = max(faces, key=area)
        x, y, width, height = [int(v) for v in selected["box"]]
        x1 = max(x, 0)
        y1 = max(y, 0)
        x2 = max(x + width, x1 + 1)
        y2 = max(y + height, y1 + 1)
        kp = selected["keypoints"]
        keypoints = np.array(
            [
                kp["left_eye"],
                kp["right_eye"],
                kp["nose"],
                kp["mouth_left"],
                kp["mouth_right"],
            ],
            dtype=np.float32,
        )
        return DetectionResult(
            bbox=[x1, y1, x2, y2],
            score=float(selected["confidence"]),
            keypoints=keypoints,
        )

    def detect_faces(self, image: np.ndarray) -> list[dict]:
        if image is None or not hasattr(image, "shape"):
            raise FaceCompareError("Image not valid", code="invalid_image")

        height, width, _ = image.shape
        stage_status = StageStatus(width=width, height=height)

        m = 12 / self.min_face_size
        min_layer = np.amin([height, width]) * m
        scales = self._compute_scale_pyramid(m, min_layer)

        total_boxes, stage_status = self._stage1(image, scales, stage_status)
        total_boxes, stage_status = self._stage2(image, total_boxes, stage_status)
        total_boxes, points = self._stage3(image, total_boxes, stage_status)

        if total_boxes.size == 0:
            return []

        results = []
        for bounding_box, keypoints in zip(total_boxes, points.T):
            x = max(0, int(bounding_box[0]))
            y = max(0, int(bounding_box[1]))
            width = int(bounding_box[2] - x)
            height = int(bounding_box[3] - y)
            results.append(
                {
                    "box": [x, y, width, height],
                    "confidence": float(bounding_box[-1]),
                    "keypoints": {
                        "left_eye": (int(keypoints[0]), int(keypoints[5])),
                        "right_eye": (int(keypoints[1]), int(keypoints[6])),
                        "nose": (int(keypoints[2]), int(keypoints[7])),
                        "mouth_left": (int(keypoints[3]), int(keypoints[8])),
                        "mouth_right": (int(keypoints[4]), int(keypoints[9])),
                    },
                }
            )
        return results

    def _resolve_providers(self) -> list[str]:
        available = ort.get_available_providers()
        if self.settings.onnx_provider in available:
            return [self.settings.onnx_provider]
        return [available[0]]

    def _create_session(self, model_name: str) -> ort.InferenceSession:
        resource = files("mtcnn_cv2").joinpath(model_name)
        with as_file(resource) as path:
            return ort.InferenceSession(str(path), providers=self.providers)

    def _compute_scale_pyramid(self, m: float, min_layer: float) -> list[float]:
        scales = []
        factor_count = 0
        while min_layer >= 12:
            scales.append(m * np.power(self.scale_factor, factor_count))
            min_layer *= self.scale_factor
            factor_count += 1
        return scales

    @staticmethod
    def _scale_image(image: np.ndarray, scale: float) -> np.ndarray:
        import cv2

        height, width, _ = image.shape
        width_scaled = int(np.ceil(width * scale))
        height_scaled = int(np.ceil(height * scale))
        resized = cv2.resize(image, (width_scaled, height_scaled), interpolation=cv2.INTER_AREA)
        return (resized - 127.5) * 0.0078125

    @staticmethod
    def _generate_bounding_box(imap: np.ndarray, reg: np.ndarray, scale: float, threshold: float) -> tuple[np.ndarray, np.ndarray]:
        stride = 2
        cellsize = 12

        imap = np.transpose(imap)
        dx1 = np.transpose(reg[:, :, 0])
        dy1 = np.transpose(reg[:, :, 1])
        dx2 = np.transpose(reg[:, :, 2])
        dy2 = np.transpose(reg[:, :, 3])
        y, x = np.where(imap >= threshold)

        if y.shape[0] == 1:
            dx1 = np.flipud(dx1)
            dy1 = np.flipud(dy1)
            dx2 = np.flipud(dx2)
            dy2 = np.flipud(dy2)

        score = imap[(y, x)]
        reg = np.transpose(np.vstack([dx1[(y, x)], dy1[(y, x)], dx2[(y, x)], dy2[(y, x)]]))

        if reg.size == 0:
            reg = np.empty(shape=(0, 3))

        bb = np.transpose(np.vstack([y, x]))
        q1 = np.fix((stride * bb + 1) / scale)
        q2 = np.fix((stride * bb + cellsize) / scale)
        bounding_box = np.hstack([q1, q2, np.expand_dims(score, 1), reg])
        return bounding_box, reg

    @staticmethod
    def _nms(boxes: np.ndarray, threshold: float, method: str) -> np.ndarray:
        if boxes.size == 0:
            return np.empty((0, 3))

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        score = boxes[:, 4]
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        sorted_score = np.argsort(score)
        pick = np.zeros_like(score, dtype=np.int16)
        counter = 0

        while sorted_score.size > 0:
            i = sorted_score[-1]
            pick[counter] = i
            counter += 1
            idx = sorted_score[0:-1]

            xx1 = np.maximum(x1[i], x1[idx])
            yy1 = np.maximum(y1[i], y1[idx])
            xx2 = np.minimum(x2[i], x2[idx])
            yy2 = np.minimum(y2[i], y2[idx])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h

            if method == "Min":
                overlap = inter / np.minimum(area[i], area[idx])
            else:
                overlap = inter / (area[i] + area[idx] - inter)

            sorted_score = sorted_score[np.where(overlap <= threshold)]

        return pick[0:counter]

    @staticmethod
    def _pad(total_boxes: np.ndarray, width: int, height: int) -> tuple[np.ndarray, ...]:
        tmpw = (total_boxes[:, 2] - total_boxes[:, 0] + 1).astype(np.int32)
        tmph = (total_boxes[:, 3] - total_boxes[:, 1] + 1).astype(np.int32)
        numbox = total_boxes.shape[0]
        dx = np.ones(numbox, dtype=np.int32)
        dy = np.ones(numbox, dtype=np.int32)
        edx = tmpw.copy().astype(np.int32)
        edy = tmph.copy().astype(np.int32)
        x = total_boxes[:, 0].copy().astype(np.int32)
        y = total_boxes[:, 1].copy().astype(np.int32)
        ex = total_boxes[:, 2].copy().astype(np.int32)
        ey = total_boxes[:, 3].copy().astype(np.int32)

        tmp = np.where(ex > width)
        edx.flat[tmp] = np.expand_dims(-ex[tmp] + width + tmpw[tmp], 1)
        ex[tmp] = width
        tmp = np.where(ey > height)
        edy.flat[tmp] = np.expand_dims(-ey[tmp] + height + tmph[tmp], 1)
        ey[tmp] = height
        tmp = np.where(x < 1)
        dx.flat[tmp] = np.expand_dims(2 - x[tmp], 1)
        x[tmp] = 1
        tmp = np.where(y < 1)
        dy.flat[tmp] = np.expand_dims(2 - y[tmp], 1)
        y[tmp] = 1
        return dy, edy, dx, edx, y, ey, x, ex, tmpw, tmph

    @staticmethod
    def _rerec(bbox: np.ndarray) -> np.ndarray:
        height = bbox[:, 3] - bbox[:, 1]
        width = bbox[:, 2] - bbox[:, 0]
        max_side_length = np.maximum(width, height)
        bbox[:, 0] = bbox[:, 0] + width * 0.5 - max_side_length * 0.5
        bbox[:, 1] = bbox[:, 1] + height * 0.5 - max_side_length * 0.5
        bbox[:, 2:4] = bbox[:, 0:2] + np.transpose(np.tile(max_side_length, (2, 1)))
        return bbox

    @staticmethod
    def _bbreg(bounding_box: np.ndarray, reg: np.ndarray) -> np.ndarray:
        if reg.shape[1] == 1:
            reg = np.reshape(reg, (reg.shape[2], reg.shape[3]))

        w = bounding_box[:, 2] - bounding_box[:, 0] + 1
        h = bounding_box[:, 3] - bounding_box[:, 1] + 1
        b1 = bounding_box[:, 0] + reg[:, 0] * w
        b2 = bounding_box[:, 1] + reg[:, 1] * h
        b3 = bounding_box[:, 2] + reg[:, 2] * w
        b4 = bounding_box[:, 3] + reg[:, 3] * h
        bounding_box[:, 0:4] = np.transpose(np.vstack([b1, b2, b3, b4]))
        return bounding_box

    def _stage1(self, image: np.ndarray, scales: list[float], stage_status: StageStatus) -> tuple[np.ndarray, StageStatus]:
        total_boxes = np.empty((0, 9))
        status = stage_status

        for scale in scales:
            scaled_image = self._scale_image(image, scale)
            img_x = np.expand_dims(scaled_image, 0).astype(np.float32)
            img_y = np.transpose(img_x, (0, 2, 1, 3))
            out = self.pnet_session.run(None, {self.pnet_input_name: img_y})
            out0 = np.transpose(out[0], (0, 2, 1, 3))
            out1 = np.transpose(out[1], (0, 2, 1, 3))
            boxes, _ = self._generate_bounding_box(
                out1[0, :, :, 1].copy(),
                out0[0, :, :, :].copy(),
                scale,
                self.thresholds[0],
            )
            pick = self._nms(boxes.copy(), 0.5, "Union")
            if boxes.size > 0 and pick.size > 0:
                boxes = boxes[pick, :]
                total_boxes = np.append(total_boxes, boxes, axis=0)

        if total_boxes.shape[0] > 0:
            pick = self._nms(total_boxes.copy(), 0.7, "Union")
            total_boxes = total_boxes[pick, :]
            regw = total_boxes[:, 2] - total_boxes[:, 0]
            regh = total_boxes[:, 3] - total_boxes[:, 1]
            qq1 = total_boxes[:, 0] + total_boxes[:, 5] * regw
            qq2 = total_boxes[:, 1] + total_boxes[:, 6] * regh
            qq3 = total_boxes[:, 2] + total_boxes[:, 7] * regw
            qq4 = total_boxes[:, 3] + total_boxes[:, 8] * regh
            total_boxes = np.transpose(np.vstack([qq1, qq2, qq3, qq4, total_boxes[:, 4]]))
            total_boxes = self._rerec(total_boxes.copy())
            total_boxes[:, 0:4] = np.fix(total_boxes[:, 0:4]).astype(np.int32)
            status = StageStatus(width=stage_status.width, height=stage_status.height)
            status.update(self._pad(total_boxes.copy(), stage_status.width, stage_status.height))

        return total_boxes, status

    def _stage2(self, image: np.ndarray, total_boxes: np.ndarray, stage_status: StageStatus) -> tuple[np.ndarray, StageStatus]:
        import cv2

        num_boxes = total_boxes.shape[0]
        if num_boxes == 0:
            return total_boxes, stage_status

        tempimg = np.zeros(shape=(24, 24, 3, num_boxes))
        for k in range(num_boxes):
            tmp = np.zeros((int(stage_status.tmph[k]), int(stage_status.tmpw[k]), 3))
            tmp[stage_status.dy[k] - 1 : stage_status.edy[k], stage_status.dx[k] - 1 : stage_status.edx[k], :] = image[
                stage_status.y[k] - 1 : stage_status.ey[k], stage_status.x[k] - 1 : stage_status.ex[k], :
            ]
            if (tmp.shape[0] > 0 and tmp.shape[1] > 0) or (tmp.shape[0] == 0 and tmp.shape[1] == 0):
                tempimg[:, :, :, k] = cv2.resize(tmp, (24, 24), interpolation=cv2.INTER_AREA)
            else:
                return np.empty(shape=(0,)), stage_status

        tempimg = ((tempimg - 127.5) * 0.0078125).astype(np.float32)
        tempimg1 = np.transpose(tempimg, (3, 1, 0, 2))
        out = self.rnet_session.run(None, {self.rnet_input_name: tempimg1})
        out0 = np.transpose(out[0])
        out1 = np.transpose(out[1])
        score = out1[1, :]
        ipass = np.where(score > self.thresholds[1])
        total_boxes = np.hstack([total_boxes[ipass[0], 0:4].copy(), np.expand_dims(score[ipass].copy(), 1)])
        mv = out0[:, ipass[0]]

        if total_boxes.shape[0] > 0:
            pick = self._nms(total_boxes, 0.7, "Union")
            total_boxes = total_boxes[pick, :]
            total_boxes = self._bbreg(total_boxes.copy(), np.transpose(mv[:, pick]))
            total_boxes = self._rerec(total_boxes.copy())

        return total_boxes, stage_status

    def _stage3(self, image: np.ndarray, total_boxes: np.ndarray, stage_status: StageStatus) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        num_boxes = total_boxes.shape[0]
        if num_boxes == 0:
            return total_boxes, np.empty(shape=(0,))

        total_boxes = np.fix(total_boxes).astype(np.int32)
        status = StageStatus(width=stage_status.width, height=stage_status.height)
        status.update(self._pad(total_boxes.copy(), stage_status.width, stage_status.height))
        tempimg = np.zeros((48, 48, 3, num_boxes))

        for k in range(num_boxes):
            tmp = np.zeros((int(status.tmph[k]), int(status.tmpw[k]), 3))
            tmp[status.dy[k] - 1 : status.edy[k], status.dx[k] - 1 : status.edx[k], :] = image[
                status.y[k] - 1 : status.ey[k], status.x[k] - 1 : status.ex[k], :
            ]
            if (tmp.shape[0] > 0 and tmp.shape[1] > 0) or (tmp.shape[0] == 0 and tmp.shape[1] == 0):
                tempimg[:, :, :, k] = cv2.resize(tmp, (48, 48), interpolation=cv2.INTER_AREA)
            else:
                return np.empty(shape=(0,)), np.empty(shape=(0,))

        tempimg = ((tempimg - 127.5) * 0.0078125).astype(np.float32)
        tempimg1 = np.transpose(tempimg, (3, 1, 0, 2))
        out = self.onet_session.run(None, {self.onet_input_name: tempimg1})
        out0 = np.transpose(out[0])
        out1 = np.transpose(out[1])
        out2 = np.transpose(out[2])
        score = out2[1, :]
        points = out1
        ipass = np.where(score > self.thresholds[2])
        points = points[:, ipass[0]]
        total_boxes = np.hstack([total_boxes[ipass[0], 0:4].copy(), np.expand_dims(score[ipass].copy(), 1)])
        mv = out0[:, ipass[0]]
        w = total_boxes[:, 2] - total_boxes[:, 0] + 1
        h = total_boxes[:, 3] - total_boxes[:, 1] + 1
        points[0:5, :] = np.tile(w, (5, 1)) * points[0:5, :] + np.tile(total_boxes[:, 0], (5, 1)) - 1
        points[5:10, :] = np.tile(h, (5, 1)) * points[5:10, :] + np.tile(total_boxes[:, 1], (5, 1)) - 1

        if total_boxes.shape[0] > 0:
            total_boxes = self._bbreg(total_boxes.copy(), np.transpose(mv))
            pick = self._nms(total_boxes.copy(), 0.7, "Min")
            total_boxes = total_boxes[pick, :]
            points = points[:, pick]

        return total_boxes, points
