"""YOLO-pose inference with ONNX Runtime, for GPUs PyTorch cannot use on Windows (AMD / Intel via DirectML).

Export once:  python scripts/export_pose.py --model yolo11m-pose.pt --format onnx --imgsz 640
Then set:     POSE_MODEL=yolo11m-pose.onnx  POSE_DEVICE=directml  (pip install onnxruntime-directml)

Pipeline: letterbox -> ONNX model -> decode (box, score, 17 keypoints) -> NMS -> ByteTrack (ultralytics'
implementation, with a simple IoU tracker as fallback) -> Detection objects with stable track ids.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import cv2
import numpy as np

from .learning.devices import onnx_providers
from .types import Detection

log = logging.getLogger(__name__)


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, (left, top)


class _Dets:
    """The minimal 'results' interface ultralytics' BYTETracker.update() reads."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy, self.conf = xyxy, conf
        self.cls = np.zeros(len(conf), dtype=np.float32)
        self.xywh = np.concatenate([(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], 1) if len(xyxy) else np.zeros((0, 4))

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, i) -> "_Dets":
        return _Dets(self.xyxy[i], self.conf[i])


class IoUTracker:
    """Greedy IoU matcher: used only if ultralytics' ByteTrack cannot be imported."""

    def __init__(self, max_age: int = 30, iou_thr: float = 0.3) -> None:
        self.tracks: dict[int, tuple[np.ndarray, int]] = {}
        self.next_id = 1
        self.max_age, self.iou_thr = max_age, iou_thr

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)

    def update(self, dets: _Dets, _img=None) -> np.ndarray:
        out, used = [], set()
        for i in np.argsort(-dets.conf):
            box = dets.xyxy[i]
            best, best_iou = None, self.iou_thr
            for tid, (tb, _) in self.tracks.items():
                if tid in used:
                    continue
                iou = self._iou(box, tb)
                if iou > best_iou:
                    best, best_iou = tid, iou
            if best is None:
                best, self.next_id = self.next_id, self.next_id + 1
            used.add(best)
            self.tracks[best] = (box, 0)
            out.append([*box, best, dets.conf[i], 0, i])
        for tid in list(self.tracks):
            if tid not in used:
                box, age = self.tracks[tid]
                if age + 1 > self.max_age:
                    del self.tracks[tid]
                else:
                    self.tracks[tid] = (box, age + 1)
        return np.array(out) if out else np.zeros((0, 8))

    def reset(self) -> None:
        self.tracks.clear()


def make_tracker(frame_rate: int = 30):
    try:
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1,
                               new_track_thresh=0.25, track_buffer=30, match_thresh=0.8, fuse_score=True)
        try:
            return BYTETracker(args, frame_rate=frame_rate)
        except TypeError:  # newer ultralytics: BYTETracker(args)
            return BYTETracker(args)
    except Exception as e:  # ultralytics missing or API changed
        log.warning("ByteTrack unavailable (%s); using simple IoU tracker", e)
        return IoUTracker()


class OnnxPose:
    def __init__(self, path: str, imgsz: int = 640, device: str = "auto", conf: float = 0.4, iou: float = 0.5,
                 track_conf: float = 0.1) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(path, so, providers=onnx_providers(device))
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape_sz = inp.shape[2] if isinstance(inp.shape[2], int) else None
        self.imgsz = shape_sz or imgsz
        self.fp16 = "float16" in inp.type
        self.conf, self.iou = conf, iou
        self.track_conf = min(track_conf, conf)  # ByteTrack also uses low-score boxes to keep tracks alive
        self.tracker = make_tracker()
        self._bt_ok = True
        log.info("ONNX pose %s on %s (imgsz %d)", path, self.session.get_providers()[0], self.imgsz)

    @property
    def provider(self) -> str:
        return self.session.get_providers()[0]

    def reset(self) -> None:
        self.tracker.reset()

    def detect(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lb, r, (px, py) = letterbox(img, self.imgsz)
        x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float16 if self.fp16 else np.float32) / 255.0
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0][0]  # (56, A)
        out = out.T.astype(np.float32)
        keep = out[:, 4] > self.track_conf
        out = out[keep]
        if not len(out):
            return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3))
        cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        idx = cv2.dnn.NMSBoxes(np.stack([cx - w / 2, cy - h / 2, w, h], 1).tolist(), out[:, 4].tolist(), self.track_conf, self.iou)
        idx = np.array(idx).reshape(-1)
        out = out[idx]
        boxes = np.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2,
                          out[:, 0] + out[:, 2] / 2, out[:, 1] + out[:, 3] / 2], 1)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / r
        kps = out[:, 5:].reshape(-1, 17, 3).copy()
        kps[..., 0] = (kps[..., 0] - px) / r
        kps[..., 1] = (kps[..., 1] - py) / r
        H, W = img.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
        return boxes, out[:, 4], kps

    def __call__(self, img: np.ndarray) -> list[Detection]:
        boxes, conf, kps = self.detect(img)
        dets = _Dets(boxes.astype(np.float32), conf.astype(np.float32))
        try:
            tracks = self.tracker.update(dets, img)
        except Exception as e:
            if not self._bt_ok:
                raise
            log.warning("ByteTrack update failed (%s); switching to IoU tracker", e)
            self._bt_ok, self.tracker = False, IoUTracker()
            tracks = self.tracker.update(dets, img)
        result = []
        for t in tracks:
            i = int(t[-1])
            if i >= len(conf) or conf[i] < self.conf:  # matched to a weak box: keep the track alive, but don't report it
                continue
            result.append(Detection(track_id=int(t[4]), bbox=tuple(map(float, boxes[i])), conf=float(conf[i]), keypoints=kps[i]))
        return result
