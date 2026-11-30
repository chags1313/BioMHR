"""Local ONNX inference for InstantHMR and the YOLOX-Nano person detector."""

import math

import numpy as np

from .config import settings


_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def session(path, device):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = settings.threads
    options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    if device == "cuda" and len(providers) == 1:
        raise RuntimeError("CUDA video inference needs onnxruntime-gpu.")
    model = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if device == "cuda" and model.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA video inference needs a working onnxruntime-gpu installation.")
    return model


def _grid(height, width, stride):
    y, x = np.mgrid[:height // stride, :width // stride]
    return np.column_stack([x.ravel(), y.ravel()])


class PersonDetector:
    def __init__(self, path, device, confidence):
        self.model = session(path, device)
        self.input_name = self.model.get_inputs()[0].name
        self.confidence = confidence
        self.size = 416
        strides = (8, 16, 32)
        levels = [_grid(self.size, self.size, stride) for stride in strides]
        self.grid = np.concatenate(levels).astype(np.float32)
        self.stride = np.repeat(strides, [len(level) for level in levels])[:, None]

    def __call__(self, rgb):
        import cv2

        h, w = rgb.shape[:2]
        scale = self.size / max(h, w)
        width, height = max(1, int(w * scale)), max(1, int(h * scale))
        padded = np.full((self.size, self.size, 3), 114, np.uint8)
        padded[:height, :width] = cv2.resize(rgb[..., ::-1], (width, height))
        feed = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        raw, = self.model.run(None, {self.input_name: feed})
        raw = raw[0]
        score = raw[:, 4] * raw[:, 5]
        keep = score >= self.confidence
        if not keep.any():
            return np.empty((0, 4)), np.empty(0)
        raw, score = raw[keep], score[keep]
        center = (raw[:, :2] + self.grid[keep]) * self.stride[keep] / scale
        size = np.exp(raw[:, 2:4]) * self.stride[keep] / scale
        boxes = np.column_stack([center - size / 2, size])
        picked = np.asarray(cv2.dnn.NMSBoxes(
            boxes.tolist(), score.tolist(), self.confidence, 0.45,
        )).reshape(-1)
        if not len(picked):
            return np.empty((0, 4)), np.empty(0)
        boxes = boxes[picked[:8]]
        boxes[:, 2:] += boxes[:, :2]
        return boxes, score[picked[:8]]


class InstantPose:
    """Decode only the native pose graph. BioMHR already owns the MHR skin decoder."""

    def __init__(self, path, device):
        self.model = session(path, device)
        metadata = self.model.get_modelmeta().custom_metadata_map
        self.size = int(metadata.get("image_size", 288))
        self.cliff = metadata.get("cliff_focal", "true") == "true"
        if int(metadata.get("crops", 0)):
            raise ValueError("Use the standard InstantHMR graph without integrated kinematic refinement.")

    def focal_px(self, height, width):
        return (1.05 if self.cliff else 1.0) * math.hypot(height, width)

    def predict(self, rgb, box, focal):
        import cv2

        h, w = rgb.shape[:2]
        center = (box[:2] + box[2:]) / 2
        size = float(max(box[2:] - box[:2]))
        if self.cliff:
            x, y = (center - [w / 2, h / 2]) / focal
            condition = [math.atan(x), math.atan(y), size / focal]
        else:
            x, y = 2 * center / [w, h] - 1
            condition = [x, y, size / max(w, h)]
        # Pixel-center sampling and 1.2 crop expansion from the InstantHMR export.
        start = np.floor(center - 0.60 * size)
        stop = np.ceil(center + 0.60 * size)
        sx, sy = (stop - start) / self.size
        x, y = start + np.array([sx, sy]) / 2 - 0.5
        transform = np.array([[sx, 0, x], [0, sy, y]])
        crop = cv2.warpAffine(
            rgb, transform, (self.size, self.size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        image = ((crop.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1)
        fields = ("mhr_params", "shape_params", "cam_trans")
        data = self.model.run(list(fields), {
            "image": np.ascontiguousarray(image[None]),
            "cliff_cond": np.asarray([condition], np.float32),
        })
        return [item[0] for item in data]


class PoseSmoother:
    """Causal one-euro smoothing of InstantHMR root and body angles."""

    def __init__(self):
        self.last = None

    def __call__(self, pose, time_s):
        angles = pose[3:68].astype(float)
        if self.last is None or time_s - self.last > 0.30:
            self.angle, self.rate = angles, np.zeros_like(angles)
        else:
            dt = time_s - self.last
            difference = (angles - self.angle + np.pi) % (2 * np.pi) - np.pi
            a = 1 / (1 + 1 / (2 * np.pi * dt))
            self.rate += a * (difference / dt - self.rate)
            cutoff = 12 + 0.5 * abs(self.rate)
            self.angle += difference / (1 + 1 / (2 * np.pi * cutoff * dt))
        self.last = time_s
        pose = pose.copy()
        pose[3:68] = self.angle
        return pose
