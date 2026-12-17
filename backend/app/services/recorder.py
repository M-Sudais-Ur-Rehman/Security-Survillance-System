"""Footage recording. Keeps a short in-memory ring buffer of JPEG frames per device so that
event clips include the seconds *before* the event, and encodes H.264 MP4 with the ffmpeg
binary bundled by imageio-ffmpeg (plays directly in the dashboard <video> tag)."""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from ..db import SessionLocal
from ..models import Recording

log = logging.getLogger(__name__)

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None


THUMB_W = 320


def thumb_path(video: Path) -> Path:
    return Path(video).with_suffix(".jpg")


def save_thumb(img: np.ndarray, path: Path) -> bool:
    """Small JPEG poster for the recordings list (the list must never load the videos themselves)."""
    try:
        h, w = img.shape[:2]
        if w > THUMB_W:
            img = cv2.resize(img, (THUMB_W, max(1, int(h * THUMB_W / w))), interpolation=cv2.INTER_AREA)
        return bool(cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 75]))
    except Exception:  # noqa: BLE001 - a missing poster must never stop a recording
        log.exception("thumbnail %s failed", path)
        return False


_thumb_gate = threading.Semaphore(2)  # at most 2 old clips decoded at once for posters


def ensure_thumb(video: Path) -> Path | None:
    """Poster for a clip; made once from the clip (about 0.5 s in) for recordings older than posters."""
    out = thumb_path(video)
    if out.exists():
        return out
    if not Path(video).exists():
        return None
    with _thumb_gate:
        if out.exists():
            return out
        cap = cv2.VideoCapture(str(video))
        try:
            img = None
            for _ in range(8):  # ~0.5 s in at the recording rate; keep the first good frame
                ok, frame = cap.read()
                if not ok:
                    break
                img = frame
        finally:
            cap.release()
        if img is None or not save_thumb(img, out):
            return None
    return out


class _Writer:
    """Opened lazily on the first frame so the video size matches the camera.

    Cameras deliver a variable frame rate (phones adapt, networks jitter) but MP4 here is
    constant-rate, so frames are placed on a fixed timeline by their arrival time: missing slots
    repeat the previous frame, extra frames inside one slot are skipped. Clips therefore play
    back in real time instead of fast/slow motion."""
    MAX_GAP_FILL = 3.0  # seconds; longer gaps (camera offline) are not filled

    def __init__(self, path: Path, fps: float) -> None:
        self.path = path
        self.fps = fps
        self.size: tuple[int, int] | None = None
        self.gen = self.cv = None
        self.frames = 0
        self.t0: float | None = None
        self.last_img: np.ndarray | None = None
        self.thumb_saved = False

    def _open(self, size: tuple[int, int]) -> None:
        self.size = size
        path, fps = self.path, self.fps
        if imageio_ffmpeg:
            self.gen = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264",
                                                  pix_fmt_out="yuv420p", macro_block_size=2, quality=6,
                                                  # index at the front: the browser can start playing and
                                                  # seeking without first reading the end of the file
                                                  output_params=["-movflags", "+faststart"])
            self.gen.send(None)
            self.cv = None
        else:  # fallback (may not play in browsers)
            self.gen = None
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, jpeg: bytes, t: float | None = None) -> None:
        t = time.time() if t is None else t
        if self.t0 is not None:
            slot = int((t - self.t0) * self.fps)
            if slot < self.frames:  # frame arrived within an already-written slot
                return
            missing = slot - self.frames
            if self.last_img is not None and 0 < missing <= self.MAX_GAP_FILL * self.fps:
                for _ in range(missing):
                    self._emit(self.last_img)
            elif missing > self.MAX_GAP_FILL * self.fps:
                self.t0 = t - self.frames / self.fps  # re-anchor after a long gap
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        if self.size is None:
            self._open((img.shape[1], img.shape[0]))
            self.t0 = t
        if (img.shape[1], img.shape[0]) != self.size:
            img = cv2.resize(img, self.size)
        self._emit(img)
        self.last_img = img
        if not self.thumb_saved and self.frames >= max(1, int(self.fps * 0.5)):
            self.thumb_saved = True
            save_thumb(img, thumb_path(self.path))

    def _emit(self, img: np.ndarray) -> None:
        if self.gen:
            self.gen.send(np.ascontiguousarray(img[:, :, ::-1]))  # BGR -> RGB
        else:
            self.cv.write(img)
        self.frames += 1

    def close(self) -> None:
        if self.gen:
            self.gen.close()
        if self.cv:
            self.cv.release()


class DeviceRecorder:
    def __init__(self, device_id: int, fps: float | None = None) -> None:
        fps = fps or settings.record_fps
        self.device_id = device_id
        self.fps = fps
        self.ring: deque[tuple[float, bytes]] = deque()
        self.writer: _Writer | None = None
        self.recording_id: int | None = None
        self.stop_at: float | None = None  # for event clips; None = manual (until stopped)
        self.lock = threading.Lock()   # the writer and the ring; held by the worker while it encodes
        self.state = threading.Lock()  # recording_id / stop_at only; never held while encoding, so the event
        #                                loop (start/extend a clip) never waits behind a slow ffmpeg write
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"rec{device_id}")
        # Frames waiting for the worker. The executor's queue has no limit: when H.264 encoding is slower than
        # the camera (busy CPU, several cameras recording) every waiting JPEG stays in memory, and the server
        # grew by gigabytes in minutes. Past this backlog new frames are dropped (the clip gets a lower frame
        # rate instead of the machine running out of memory).
        self.max_pending = max(int(fps * 2), 10)
        self.pending = 0
        self.dropped = 0
        self._pending_lock = threading.Lock()

    def submit(self, jpeg: bytes) -> None:
        """Called from the event loop for every incoming frame; encoding happens on a worker thread in order."""
        with self._pending_lock:
            if self.pending >= self.max_pending:
                self.dropped += 1
                return
            self.pending += 1
        self.executor.submit(self._push_counted, jpeg, time.time())

    def _push_counted(self, jpeg: bytes, now: float) -> None:
        try:
            self.push(jpeg, now)
        finally:
            with self._pending_lock:
                self.pending -= 1

    @property
    def active(self) -> bool:
        return self.recording_id is not None

    def push(self, jpeg: bytes, now: float | None = None) -> None:
        now = now or time.time()
        with self.lock:
            self.ring.append((now, jpeg))
            while self.ring and now - self.ring[0][0] > settings.clip_pre_seconds:
                self.ring.popleft()
            if self.writer:
                self.writer.write(jpeg, now)
                with self.state:
                    due = self.stop_at is not None and now >= self.stop_at
                if due:
                    self._finish()

    def start(self, trigger: str = "manual") -> int:
        """Start (or extend) a recording. The DB row is created now; the file is opened on the
        recorder thread so that it gets the pre-event ring buffer first, in order."""
        with self.state:
            if self.recording_id is not None:
                if trigger == "event" and self.stop_at:  # extend an ongoing event clip
                    self.stop_at = max(self.stop_at, time.time() + settings.clip_post_seconds)
                return self.recording_id
            ts = datetime.now(timezone.utc)
            folder = settings.recordings_dir / str(self.device_id)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{ts:%Y%m%d_%H%M%S}_{trigger}.mp4"
            with SessionLocal() as db:
                rec = Recording(device_id=self.device_id, started_at=ts, path=str(path), trigger=trigger)
                db.add(rec)
                db.commit()
                self.recording_id = rec.id
            self.stop_at = time.time() + settings.clip_post_seconds if trigger == "event" else None
        self.executor.submit(self._begin, path)
        log.info("Recording %s started -> %s", self.recording_id, path)
        return self.recording_id

    def _begin(self, path: Path) -> None:
        with self.lock:
            self.writer = _Writer(path, self.fps)
            for t, jpeg in self.ring:  # pre-event buffer
                self.writer.write(jpeg, t)

    def stop(self) -> None:
        self.executor.submit(self._stop_locked)

    def _stop_locked(self) -> None:
        with self.lock:
            self._finish()

    def _finish(self) -> None:
        if not self.writer:
            return
        frames = self.writer.frames
        self.writer.close()
        with SessionLocal() as db:
            rec = db.get(Recording, self.recording_id)
            if rec:
                rec.ended_at = datetime.now(timezone.utc)
                rec.frames = frames
                db.commit()
        log.info("Recording %s finished (%d frames)", self.recording_id, frames)
        self.writer = None
        with self.state:
            self.recording_id = None
            self.stop_at = None
