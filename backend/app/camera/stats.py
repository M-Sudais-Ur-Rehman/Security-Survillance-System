"""Per-camera stream health: rolling frame rates, latency, drops, reconnects -> ok/degraded/stalled/offline.

Updated from the ingest side (frame received) and the processing side (frame analysed). Snapshot
is broadcast to dashboards as {"type":"camera_health", ...} about once a second and served by
GET /api/cameras/health.
"""
import time
from collections import deque
from dataclasses import dataclass, field

STALL_SECONDS = 3.0      # connected but no frame for this long -> "stalled"
WINDOW_SECONDS = 5.0     # rolling window for rates


class _Rate:
    """Events per second over a sliding window (with an optional value sum, e.g. bytes)."""

    def __init__(self, window: float = WINDOW_SECONDS) -> None:
        self.window = window
        self.items: deque[tuple[float, float]] = deque()

    def add(self, value: float = 1.0, now: float | None = None) -> None:
        now = now or time.time()
        self.items.append((now, value))
        self._trim(now)

    def _trim(self, now: float) -> None:
        while self.items and now - self.items[0][0] > self.window:
            self.items.popleft()

    def rate(self, now: float | None = None) -> float:
        now = now or time.time()
        self._trim(now)
        if len(self.items) < 2:
            return float(len(self.items)) / self.window
        span = max(now - self.items[0][0], 1e-3)
        span = max(span, min(self.window, 1.0))
        return len(self.items) / span

    def sum_rate(self, now: float | None = None) -> float:
        now = now or time.time()
        self._trim(now)
        return sum(v for _, v in self.items) / self.window


class _Ewma:
    def __init__(self, alpha: float = 0.2) -> None:
        self.alpha = alpha
        self.value: float | None = None

    def add(self, x: float) -> None:
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value


@dataclass
class StreamStats:
    device_id: int
    kind: str = "phone"
    target_fps: float = 8.0
    connected: bool = False
    connected_since: float | None = None
    last_frame_at: float | None = None
    frames_in: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0          # superseded in the 1-slot mailbox before analysis
    decode_errors: int = 0
    reconnects: int = 0
    last_error: str | None = None
    width: int = 0
    height: int = 0
    brightness: float | None = None   # mean luma 0..255
    sharpness: float | None = None    # variance of Laplacian
    low_light: bool = False
    enhanced: bool = False
    tamper: str | None = None          # covered | defocused | moved (app/camera/tamper.py)
    rtt_ms: float | None = None
    clock_offset_ms: float | None = None  # server_clock - phone_clock
    _in: _Rate = field(default_factory=_Rate)
    _proc: _Rate = field(default_factory=_Rate)
    _bytes: _Rate = field(default_factory=_Rate)
    _latency: _Ewma = field(default_factory=_Ewma)      # capture -> analysed (end-to-end)
    _net: _Ewma = field(default_factory=_Ewma)          # capture -> received at server
    _infer: _Ewma = field(default_factory=_Ewma)        # analysis time

    # ---------- ingest side ----------
    def on_connect(self) -> None:
        if self.connected_since is not None:
            self.reconnects += 1
        self.connected = True
        self.connected_since = time.time()
        self.last_error = None

    def on_disconnect(self, error: str | None = None) -> None:
        self.connected = False
        if error:
            self.last_error = error

    def on_frame(self, nbytes: int, t_capture_ms: float | None = None, now: float | None = None) -> None:
        now = now or time.time()
        self.frames_in += 1
        self.last_frame_at = now
        self._in.add(1, now)
        self._bytes.add(nbytes, now)
        if t_capture_ms is not None and self.clock_offset_ms is not None:
            self._net.add(max(0.0, now * 1000 - (t_capture_ms + self.clock_offset_ms)))

    def on_pong(self, t_sent_ms: float, t_phone_ms: float | None, now: float | None = None) -> None:
        """NTP-style offset from a ping we sent at t_sent_ms (server clock) answered with the phone clock."""
        now_ms = (now or time.time()) * 1000
        rtt = now_ms - t_sent_ms
        if rtt < 0 or rtt > 30_000:
            return
        self.rtt_ms = rtt if self.rtt_ms is None else 0.7 * self.rtt_ms + 0.3 * rtt
        if t_phone_ms is not None:
            offset = (t_sent_ms + rtt / 2) - t_phone_ms
            # keep the offset measured with the lowest RTT seen recently (least queueing noise)
            if self.clock_offset_ms is None or rtt <= (self.rtt_ms or rtt) * 1.2:
                self.clock_offset_ms = offset if self.clock_offset_ms is None else 0.8 * self.clock_offset_ms + 0.2 * offset

    # ---------- processing side ----------
    def on_processed(self, infer_s: float, t_received: float, t_capture_ms: float | None,
                     now: float | None = None) -> None:
        now = now or time.time()
        self.frames_processed += 1
        self._proc.add(1, now)
        self._infer.add(infer_s * 1000)
        if t_capture_ms is not None and self.clock_offset_ms is not None:
            self._latency.add(max(0.0, now * 1000 - (t_capture_ms + self.clock_offset_ms)))
        else:
            self._latency.add((now - t_received) * 1000)

    def on_dropped(self, n: int = 1) -> None:
        self.frames_dropped += n

    def on_quality(self, brightness: float, sharpness: float, low_light: bool, enhanced: bool) -> None:
        self.brightness, self.sharpness, self.low_light, self.enhanced = brightness, sharpness, low_light, enhanced

    # ---------- derived ----------
    @property
    def fps_in(self) -> float:
        return self._in.rate()

    @property
    def fps_proc(self) -> float:
        return self._proc.rate()

    @property
    def latency_ms(self) -> float | None:
        return self._latency.value

    @property
    def infer_ms(self) -> float | None:
        return self._infer.value

    def state(self, now: float | None = None) -> str:
        now = now or time.time()
        if not self.connected:
            return "offline"
        age = now - (self.last_frame_at or self.connected_since or now)
        if age > STALL_SECONDS:
            return "stalled"
        problems = self.problems(now)
        return "degraded" if problems else "ok"

    def problems(self, now: float | None = None) -> list[str]:
        out = []
        now = now or time.time()
        if self.connected_since and now - self.connected_since > WINDOW_SECONDS:
            if self.fps_in < 0.5 * self.target_fps:
                out.append("low_fps")
        if self.latency_ms is not None and self.latency_ms > 1500:
            out.append("high_latency")
        if self.tamper:
            out.append(f"tamper_{self.tamper}")
        if self.low_light:
            out.append("low_light")
        if self.sharpness is not None and self.sharpness < 15:
            out.append("blurry")
        return out

    def snapshot(self) -> dict:
        now = time.time()
        r = lambda v, n=1: None if v is None else round(v, n)  # noqa: E731
        return {
            "type": "camera_health", "device_id": self.device_id, "kind": self.kind,
            "state": self.state(now), "problems": self.problems(now),
            "fps_in": r(self.fps_in), "fps_proc": r(self.fps_proc), "target_fps": self.target_fps,
            "kbps": r(self._bytes.sum_rate(now) * 8 / 1000, 0),
            "latency_ms": r(self.latency_ms, 0), "net_latency_ms": r(self._net.value, 0),
            "infer_ms": r(self.infer_ms, 0), "rtt_ms": r(self.rtt_ms, 0),
            "frames_in": self.frames_in, "frames_processed": self.frames_processed,
            "dropped": self.frames_dropped, "decode_errors": self.decode_errors,
            "reconnects": self.reconnects, "last_error": self.last_error,
            "last_frame_age_s": r(now - self.last_frame_at, 1) if self.last_frame_at else None,
            "uptime_s": r(now - self.connected_since, 0) if self.connected and self.connected_since else 0,
            "width": self.width, "height": self.height,
            "brightness": r(self.brightness, 0), "sharpness": r(self.sharpness, 0),
            "low_light": self.low_light, "enhanced": self.enhanced, "tamper": self.tamper,
        }
