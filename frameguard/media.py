"""Shared decoding and face preprocessing for training and inference."""

from pathlib import Path
import math

import cv2
import numpy as np
import torch

from .temporal import SAMPLE_FPS

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalise(crops):
    if crops.dtype != np.uint8 or crops.ndim != 4 or crops.shape[1:] != (224, 224, 3):
        raise ValueError("Expected uint8 RGB crops [batch, 224, 224, 3]")
    tensor = torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 3, 1, 2).float() / 255
    return (tensor - tensor.new_tensor(MEAN)[None, :, None, None]) / tensor.new_tensor(STD)[None, :, None, None]


YUNET_FILE = "face_detection_yunet_2023mar.onnx"


def detector_name(fallback_path=None):
    """Name recorded with prepared crops and checkpoints, so inference uses the detector the model was trained with."""
    return "blazeface+yunet" if fallback_path else "blazeface"


def _crop(rgb, x, y, w, h):
    """The face box widened by 20% on each side, resized to the 224 x 224 model input; None if too small."""
    height, width = rgb.shape[:2]
    if min(w, h) < 32:
        return None
    x1, y1 = max(0, int(x - w * 0.2)), max(0, int(y - h * 0.2))
    x2, y2 = min(width, int(x + w * 1.2)), min(height, int(y + h * 1.2))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None
    return (x1, y1, x2, y2), cv2.resize(rgb[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA)


class FaceDetector:
    """MediaPipe BlazeFace (short range). With fallback_path, OpenCV YuNet runs on frames where BlazeFace finds no
    face: it finds small and distant faces BlazeFace misses, but is about 6x slower, so it is not run on every frame."""

    YUNET_MAX_SIDE = 1280  # 1080p frames are detected at 1280 px wide: distant faces survive, cost stays ~0.1 s

    def __init__(self, model_path, fallback_path=None):
        if not Path(model_path).is_file():
            raise ValueError(f"Missing MediaPipe face detection asset: {model_path}. Run setup.ps1 to download it.")
        if fallback_path and not Path(fallback_path).is_file():
            raise ValueError(f"Missing YuNet face detection asset: {fallback_path}. Run setup.ps1 to download it.")
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)), min_detection_confidence=0.5))
        self.fallback = cv2.FaceDetectorYN.create(str(fallback_path), "", (320, 320), 0.8, 0.3, 50) if fallback_path else None
        self.name = detector_name(fallback_path)

    def detect(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        detections = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)).detections
        boxes = [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width, d.bounding_box.height) for d in detections]
        if not boxes and self.fallback is not None:
            boxes = self._yunet(bgr)
        return [face for face in (_crop(rgb, *box) for box in boxes) if face is not None]

    def _yunet(self, bgr):
        height, width = bgr.shape[:2]
        scale = min(1.0, self.YUNET_MAX_SIDE / max(height, width))
        image = cv2.resize(bgr, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        self.fallback.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.fallback.detect(image)
        return [] if faces is None else [tuple(float(v) / scale for v in face[:4]) for face in faces]

    def close(self):
        self.detector.close()


def read_image(path):
    path = Path(path)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Supported images: JPG, JPEG, PNG")
    if not path.is_file():
        raise ValueError(f"Missing image: {path}")
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def video_frames(path, max_samples=None):
    path = Path(path)
    if not path.is_file() or path.suffix.lower() != ".mp4":
        raise ValueError(f"Expected an existing MP4: {path}")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < SAMPLE_FPS:
            raise ValueError("Video needs valid frame-rate metadata and at least 8 FPS")
        index, emitted, next_time, previous = 0, 0, 0.0, -1.0
        while True:
            # grab() decodes without the colour conversion; retrieve() runs only for frames that are kept.
            if not capture.grab():
                break
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(timestamp) or timestamp <= previous:
                # shortcut: missing timestamps use nominal FPS; validate variable-frame-rate files separately.
                timestamp = index / fps
            if timestamp <= previous:
                raise ValueError("Nonmonotonic video timestamps")
            previous = timestamp
            index += 1
            if timestamp + 1e-6 < next_time:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                break
            yield timestamp, frame
            emitted += 1
            next_time = (math.floor(timestamp * SAMPLE_FPS + 1e-6) + 1) / SAMPLE_FPS
            if max_samples is not None and emitted >= max_samples:
                break
        if emitted == 0:
            raise ValueError(f"Video contains no decodable frames: {path}")
    finally:
        capture.release()


class SceneCuts:
    def __init__(self):
        self.previous = None

    def update(self, frame):
        current = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32) / 255
        # shortcut: a conservative brightness-change heuristic; validate cuts/tracking on real clips before deployment.
        cut = self.previous is not None and float(np.abs(current - self.previous).mean()) > 0.3
        self.previous = current
        return cut

