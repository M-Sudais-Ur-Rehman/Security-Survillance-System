"""Pull-based camera sources: USB webcams, RTSP / HTTP(MJPEG) IP cameras and video files.

(Phones push frames over the sensor WebSocket instead; see app/ws/sensor.py.)

Each CaptureSource runs one reader thread that:
  * opens the source with timeouts (RTSP over TCP, ffmpeg open/read timeouts),
  * reads continuously so the driver/network buffer never builds latency, but only hands a frame
    to the pipeline at most `max_fps` times per second (newest frame wins),
  * downsizes to CAPTURE_MAX_WIDTH and JPEG-encodes once (for recording + dashboard),
  * reconnects with exponential backoff (1 s -> 30 s) on open failure, read failure or EOF,
  * is watched by a watchdog: if no frame arrives for `stall_timeout` while "connected"
    (a hung driver/socket), a fresh reader generation is started and the stuck one is abandoned.

Source strings:
  "0", "1", "usb:0"            USB webcam index  (Windows: DirectShow first, then Media Foundation)
  "rtsp://user:pass@ip/stream"  RTSP camera / NVR channel / mediamtx
  "http://ip/video.mjpg"        MJPEG / HLS / any URL ffmpeg can read (e.g. IP Webcam Android app)
  "file:///path/clip.mp4", "C:/clips/a.mp4"   video file, looped, paced at its native fps
"""
from __future__ import annotations

import logging
import os
import platform
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# RTSP over TCP (UDP drops packets on Wi-Fi -> smeared frames), 5 s socket timeouts.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000|timeout;5000000")

FrameCallback = Callable[[np.ndarray, bytes, float], None]  # (BGR image, JPEG, capture time)
StatusCallback = Callable[[str, str | None], None]          # ("connected"|"disconnected", error)


@dataclass
class SourceSpec:
    kind: str          # usb | rtsp | http | file
    target: str | int  # index or URL / path
    loop: bool = True


def parse_source(source: str, kind: str | None = None) -> SourceSpec:
    s = (source or "").strip()
    if kind == "usb" or re.fullmatch(r"(usb:)?\d+", s):
        return SourceSpec("usb", int(s.split(":")[-1] or 0))
    low = s.lower()
    if low.startswith(("rtsp://", "rtsps://", "rtmp://")):
        return SourceSpec("rtsp", s)
    if low.startswith(("http://", "https://")):
        return SourceSpec("http", s)
    if low.startswith("file://"):
        s = s[7:]
    if kind in (None, "file") and s:
        return SourceSpec("file", s)
    raise ValueError(f"unrecognised camera source: {source!r}")


def redact(url: str) -> str:
    """Hide credentials in logs / API output."""
    return re.sub(r"//([^:/@]+):([^@]+)@", r"//\1:***@", str(url))


def open_capture(spec: SourceSpec, open_timeout_ms: int = 8000) -> cv2.VideoCapture:
    if spec.kind == "usb":
        apis = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if platform.system() == "Windows" else [cv2.CAP_V4L2, cv2.CAP_ANY]
        for api in apis:
            cap = cv2.VideoCapture(int(spec.target), api)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                return cap
            cap.release()
        return cv2.VideoCapture()
    if spec.kind == "file":
        if not Path(str(spec.target)).exists():
            return cv2.VideoCapture()
        return cv2.VideoCapture(str(spec.target))
    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]
    try:
        cap = cv2.VideoCapture(str(spec.target), cv2.CAP_FFMPEG, params)
    except TypeError:  # very old OpenCV without the params overload
        cap = cv2.VideoCapture(str(spec.target), cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def resize_max_width(img: np.ndarray, max_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    return cv2.resize(img, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)


class CaptureSource:
    def __init__(self, source: str, on_frame: FrameCallback, on_status: StatusCallback | None = None,
                 kind: str | None = None, max_fps: float = 15.0, max_width: int = 1280,
                 jpeg_quality: int = 80, stall_timeout: float = 6.0, name: str = "") -> None:
        self.spec = parse_source(source, kind)
        self.source = source
        self.name = name or redact(source)
        self.on_frame, self.on_status = on_frame, on_status
        self.max_fps, self.max_width, self.jpeg_quality = max_fps, max_width, jpeg_quality
        self.stall_timeout = stall_timeout
        self.generation = 0
        self.connected = False
        self.last_frame_at = 0.0
        self.last_error: str | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._watchdog: threading.Thread | None = None
        self._lock = threading.Lock()

    # ---------- lifecycle ----------
    def start(self) -> None:
        self._stop.clear()
        self._spawn_reader()
        self._watchdog = threading.Thread(target=self._watch, name=f"cam-watchdog-{self.name}", daemon=True)
        self._watchdog.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self.generation += 1
        self._set_status(False, None)

    def restart(self) -> None:
        log.info("camera %s: restart requested", self.name)
        self._spawn_reader()

    def _spawn_reader(self) -> None:
        with self._lock:
            self.generation += 1
            gen = self.generation
        t = threading.Thread(target=self._run, args=(gen,), name=f"cam-{self.name}-{gen}", daemon=True)
        self._threads = [x for x in self._threads if x.is_alive()] + [t]
        t.start()

    def _alive(self, gen: int) -> bool:
        return not self._stop.is_set() and gen == self.generation

    def _set_status(self, connected: bool, error: str | None) -> None:
        if error:
            self.last_error = error
        if connected != self.connected:
            self.connected = connected
            if self.on_status:
                try:
                    self.on_status("connected" if connected else "disconnected", error)
                except Exception:
                    log.exception("status callback failed")

    def _watch(self) -> None:
        while not self._stop.wait(1.0):
            if self.connected and time.time() - self.last_frame_at > self.stall_timeout:
                log.warning("camera %s: no frame for %.0fs, restarting reader", self.name, self.stall_timeout)
                self._set_status(False, "stalled")
                self._spawn_reader()

    # ---------- reader thread ----------
    def _run(self, gen: int) -> None:
        backoff = 1.0
        while self._alive(gen):
            cap = open_capture(self.spec)
            if not cap.isOpened():
                cap.release()
                self._set_status(False, f"cannot open {redact(str(self.spec.target))}")
                log.warning("camera %s: open failed, retry in %.0fs", self.name, backoff)
                if self._stop.wait(backoff):
                    return
                backoff = min(backoff * 2, 30.0)
                continue
            fps_native = cap.get(cv2.CAP_PROP_FPS) or 0
            pace = 1.0 / fps_native if self.spec.kind == "file" and 1 <= fps_native <= 120 else 0.0
            log.info("camera %s: opened (%s, %.0f fps native)", self.name, self.spec.kind, fps_native)
            self.last_frame_at = time.time()  # grace for the watchdog until the first frame
            self._set_status(True, None)
            backoff = 1.0
            failures = 0
            next_emit = 0.0
            next_read = time.time()
            try:
                while self._alive(gen):
                    if pace:  # files: play at native speed instead of as fast as possible
                        delay = next_read - time.time()
                        if delay > 0:
                            time.sleep(delay)
                        next_read = max(next_read + pace, time.time() - pace)
                    now = time.time()
                    if now < next_emit:
                        if not cap.grab():  # drain without decoding to colour (keeps latency at ~0)
                            failures += 1
                            if self._handle_failure(cap, failures):
                                break
                        else:
                            failures = 0
                            self.last_frame_at = time.time()
                        continue
                    ok, img = cap.read()
                    if not ok or img is None:
                        failures += 1
                        if self._handle_failure(cap, failures):
                            break
                        continue
                    failures = 0
                    t_cap = time.time()
                    self.last_frame_at = t_cap
                    next_emit = t_cap + 1.0 / self.max_fps
                    img = resize_max_width(img, self.max_width)
                    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                    if ok and self._alive(gen):
                        self.on_frame(img, buf.tobytes(), t_cap)
            except Exception as e:  # never let a driver error kill the camera for good
                log.exception("camera %s: reader crashed", self.name)
                self._set_status(False, str(e))
            finally:
                cap.release()
            if self._alive(gen):
                self._set_status(False, self.last_error or "stream ended")
                if self._stop.wait(min(backoff, 2.0)):
                    return

    def _handle_failure(self, cap: cv2.VideoCapture, failures: int) -> bool:
        """True if the capture should be reopened."""
        if self.spec.kind == "file":
            if cap.get(cv2.CAP_PROP_POS_FRAMES) > 0 and self.spec.loop:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop
                return failures > 3
            self.last_error = "end of file"
            return True
        if failures >= 10:
            self.last_error = "read failed"
            return True
        time.sleep(0.05)
        return False


def probe_usb(max_index: int = 5) -> list[dict]:
    """List USB camera indexes that open and deliver a frame (admin tool on the Devices page)."""
    found = []
    for i in range(max_index):
        cap = open_capture(SourceSpec("usb", i))
        if cap.isOpened():
            ok, img = cap.read()
            if ok and img is not None:
                found.append({"index": i, "source": str(i), "width": img.shape[1], "height": img.shape[0]})
        cap.release()
    return found


def test_source(source: str, kind: str | None = None, timeout: float = 10.0) -> dict:
    """Open a source once and grab one frame: {ok, width, height, fps, error, jpeg}."""
    try:
        spec = parse_source(source, kind)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    result: dict = {"ok": False, "error": "timeout"}

    def run() -> None:
        cap = open_capture(spec, int(timeout * 1000))
        try:
            if not cap.isOpened():
                result.update(error="cannot open source")
                return
            for _ in range(30):
                ok, img = cap.read()
                if ok and img is not None:
                    img = resize_max_width(img, 640)
                    result.update(ok=True, error=None, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or img.shape[1],
                                  height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or img.shape[0],
                                  fps=round(cap.get(cv2.CAP_PROP_FPS) or 0, 1),
                                  jpeg=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
                    return
            result.update(error="opened but no frames")
        finally:
            cap.release()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout + 2)
    return result
