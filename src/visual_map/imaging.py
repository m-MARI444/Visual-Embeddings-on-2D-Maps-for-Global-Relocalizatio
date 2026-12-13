"""Optional local RGB encoder and person masking for registered 320 x 200 images."""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

MODEL = "dinov2_vits14"
SIZE = (224, 140)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Encoder:
    """Use the locally cached model and weights. Never fetch code during replay."""

    def __init__(self, checkout, weights, threads=4):
        import torch

        self.torch = torch
        torch.set_num_threads(threads)
        weights = Path(weights)
        self.signature = f"{MODEL}-{SIZE}-cls-rgb-v1-{digest(weights)}"
        self.model = torch.hub.load(str(checkout), MODEL, source="local", pretrained=False)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval()

    def __call__(self, rgb):
        torch = self.torch
        with torch.inference_mode():
            frames = np.stack(
                [cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA) for frame in rgb]
            )
            x = torch.from_numpy(frames).float().div_(255.0)
            x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
            return torch.nn.functional.normalize(self.model(x.permute(0, 3, 1, 2)), dim=1).numpy()


HASH = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"


class People:
    def __init__(self, path, threshold=0.34):
        if digest(Path(path)) != HASH:
            raise ValueError("Expected OpenCV Zoo NanoDet 2022nov model")
        self.net = cv2.dnn.readNet(str(path))
        self.threshold = threshold

    def __call__(self, rgb):
        if rgb.shape != (200, 320, 3):
            raise ValueError("Expected a registered 320x200 RGB camera")
        image = np.zeros((416, 416, 3), np.float32)
        image[78:338] = cv2.resize(rgb, (416, 260))
        image -= np.float32([103.53, 116.28, 123.675])
        image /= np.float32([57.375, 57.12, 58.395])
        self.net.setInput(cv2.dnn.blobFromImage(image))
        out = self.net.forward(self.net.getUnconnectedOutLayersNames())
        heads = {a.shape[1:]: a[0] for a in out}
        boxes, confidence = [], []
        for stride in (8, 16, 32):
            n = 416 // stride
            scores = heads[n * n, 80][:, 0]
            ids = np.flatnonzero(scores >= self.threshold)
            if not len(ids):
                continue
            logits = heads[n * n, 32][ids].reshape(-1, 4, 8)
            weights = np.exp(logits - logits.max(axis=2, keepdims=True))
            distances = (weights @ np.arange(8)) / weights.sum(axis=2) * stride
            xy = np.c_[ids % n, ids // n] * stride + (stride - 1) / 2
            lo = (xy - distances[:, :2] - [0, 78]) / 1.3
            hi = (xy + distances[:, 2:] - [0, 78]) / 1.3
            boxes.extend(np.c_[lo, hi - lo].tolist())
            confidence.extend(scores[ids].tolist())
        result = []
        if boxes:
            for i in np.array(cv2.dnn.NMSBoxes(boxes, confidence, self.threshold, 0.5)).reshape(-1):
                x, y, w, h = boxes[i]
                left, top = max(0, int(x) - 4), max(0, int(y) - 4)
                right, bottom = min(320, int(np.ceil(x + w)) + 4), min(200, int(np.ceil(y + h)) + 4)
                if right > left and bottom > top:
                    result.append([left, top, right, bottom, round(confidence[i], 5)])
        return result


def mask(boxes):
    m = np.zeros((200, 320), np.uint8)
    for x, y, u, v, _ in boxes:
        m[y:v, x:u] = 255
    return m


def masked_rgb(image, boxes):
    rgb = image.copy()
    rgb[mask(boxes) > 0] = (124, 116, 104)
    return rgb


class ThumbnailEncoder:
    """Mean-centered 16 x 12 RGB baseline with the same interface as Encoder."""

    signature = "rgb-16x12-area-centered-unit-v1"

    def __call__(self, rgb):
        frames = np.asarray(rgb)
        if (frames.ndim != 4 or frames.shape[-1] != 3 or min(frames.shape) == 0
                or frames.dtype != np.uint8):
            raise ValueError("Expected a nonempty batch of uint8 RGB images")
        values = np.stack([
            cv2.resize(frame, (16, 12), interpolation=cv2.INTER_AREA).ravel()
            for frame in frames
        ]).astype(float)
        values -= values.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("A constant thumbnail has no cosine direction")
        return values / norms
