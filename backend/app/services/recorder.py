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


class _Writer:
    """Opened lazily on the first frame so the video size matches the camera."""
    def __init__(self, path: Path, fps: float) -> None:
        self.path = path
        self.fps = fps
        self.size: tuple[int, int] | None = None
        self.gen = self.cv = None
        self.frames = 0

    def _open(self, size: tuple[int, int]) -> None:
        self.size = size
        path, fps = self.path, self.fps
        if imageio_ffmpeg:
            self.gen = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264",
                                                  pix_fmt_out="yuv420p", macro_block_size=2, quality=6)
            self.gen.send(None)
            self.cv = None
        else:  # fallback (may not play in browsers)
            self.gen = None
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, jpeg: bytes) -> None:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        if self.size is None:
            self._open((img.shape[1], img.shape[0]))
        if (img.shape[1], img.shape[0]) != self.size:
            img = cv2.resize(img, self.size)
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
    def __init__(self, device_id: int, fps: float = 8.0) -> None:
        self.device_id = device_id
        self.fps = fps
        self.ring: deque[tuple[float, bytes]] = deque()
        self.writer: _Writer | None = None
        self.recording_id: int | None = None
        self.stop_at: float | None = None  # for event clips; None = manual (until stopped)
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"rec{device_id}")

    def submit(self, jpeg: bytes) -> None:
        """Called from the event loop for every incoming frame; encoding happens on a worker thread in order."""
        self.executor.submit(self.push, jpeg)

    @property
    def active(self) -> bool:
        return self.recording_id is not None

    def push(self, jpeg: bytes) -> None:
        now = time.time()
        with self.lock:
            self.ring.append((now, jpeg))
            while self.ring and now - self.ring[0][0] > settings.clip_pre_seconds:
                self.ring.popleft()
            if self.writer:
                self.writer.write(jpeg)
                if self.stop_at and now >= self.stop_at:
                    self._finish()

    def start(self, trigger: str = "manual") -> int:
        """Start (or extend) a recording. The DB row is created now; the file is opened on the
        recorder thread so that it gets the pre-event ring buffer first, in order."""
        with self.lock:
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
            for _, jpeg in self.ring:  # pre-event buffer
                self.writer.write(jpeg)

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
        self.recording_id = None
        self.stop_at = None
