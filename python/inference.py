"""YuNet inference helpers: OpenCV FaceDetectorYN and ONNX Runtime."""
import math
import cv2
import numpy as np

if __package__:
    from .benchmark_defaults import INPUT_SIZE, NMS_THRESHOLD, SCORE_THRESHOLD, STRIDES
else:
    from benchmark_defaults import INPUT_SIZE, NMS_THRESHOLD, SCORE_THRESHOLD, STRIDES


class OpenCVDetector:
    def __init__(self, model, size=(INPUT_SIZE, INPUT_SIZE),
                 score=SCORE_THRESHOLD, nms=NMS_THRESHOLD):
        self.size = size
        self.detector = cv2.FaceDetectorYN.create(str(model), "", size, score, nms, 5000)

    def detect(self, image):
        h, w = image.shape[:2]
        resized = cv2.resize(image, self.size)
        _, faces = self.detector.detect(resized)
        if faces is None:
            return []
        return [[float(f[0] * w / self.size[0]), float(f[1] * h / self.size[1]),
                 float(f[2] * w / self.size[0]), float(f[3] * h / self.size[1]), float(f[14])] for f in faces]

def decode(outputs, width, height, score_threshold=SCORE_THRESHOLD, nms_threshold=NMS_THRESHOLD):
    """Decode OpenCV Zoo 2023mar cls/obj/bbox heads. Coordinates are xywh."""
    boxes, scores = [], []
    for stride in STRIDES:
        cls = np.asarray(outputs[f"cls_{stride}"]).reshape(-1)
        obj = np.asarray(outputs[f"obj_{stride}"]).reshape(-1)
        bbox = np.asarray(outputs[f"bbox_{stride}"]).reshape(-1, 4)
        rows, cols = height // stride, width // stride
        if len(cls) != rows * cols or len(obj) != len(cls) or len(bbox) != len(cls):
            raise ValueError(f"Unexpected YuNet stride {stride} output shape")
        confidences = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
        for idx in np.flatnonzero(confidences >= score_threshold):
            dx, dy, dw, dh = bbox[idx]
            cx = (idx % cols + dx) * stride
            cy = (idx // cols + dy) * stride
            bw = math.exp(float(np.clip(dw, -50, 50))) * stride
            bh = math.exp(float(np.clip(dh, -50, 50))) * stride
            boxes.append([float(cx-bw/2), float(cy-bh/2), float(bw), float(bh)])
            scores.append(float(confidences[idx]))
    if not boxes:
        return []
    indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold, nms_threshold, top_k=5000)
    return [boxes[int(i)] + [scores[int(i)]] for i in np.asarray(indices).reshape(-1)]

class ORTDetector:
    def __init__(self, model, size=(INPUT_SIZE, INPUT_SIZE),
                 score=SCORE_THRESHOLD, nms=NMS_THRESHOLD, *, session_options=None):
        import onnxruntime as ort
        self.size, self.score, self.nms = size, score, nms
        self.session = ort.InferenceSession(
            str(model), sess_options=session_options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0]
        shape = self.input.shape
        if len(shape) != 4:
            raise ValueError(f"Expected NCHW model input, got {shape}")
        if any(isinstance(shape[i], int) and shape[i] != size[3-i] for i in (2, 3)):
            raise ValueError(f"Model input {shape} does not match requested width/height {size}")
        self.dtype = np.float16 if self.input.type == "tensor(float16)" else np.float32

    def detect(self, image):
        h, w = image.shape[:2]
        tensor = cv2.resize(image, self.size).transpose(2, 0, 1)[None].astype(self.dtype)
        outputs = self.session.run(None, {self.input.name: tensor})
        by_name = dict(zip((x.name for x in self.session.get_outputs()), outputs))
        detections = decode(by_name, *self.size, self.score, self.nms)
        return [[b[0]*w/self.size[0], b[1]*h/self.size[1], b[2]*w/self.size[0], b[3]*h/self.size[1], b[4]] for b in detections]
