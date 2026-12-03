"""Adaptive quality control for phone streams (AIMD, like a video-call bitrate controller).

The server knows how fast it can analyse frames and how long frames take to arrive; the phone
knows nothing. Every ADJUST_EVERY seconds the controller looks at the stream stats and sends the
phone a new {"type":"config", fps, width, quality} when something should change:

  * network congested (net latency or RTT high, or acks lagging)  -> multiplicative decrease
  * server busy (analysis can't keep up)                          -> lower fps toward what it can do
  * all healthy for a while                                       -> additive increase toward the cap
"""
from dataclasses import dataclass

WIDTHS = [320, 480, 640, 800, 960, 1280]


@dataclass
class StreamConfig:
    fps: float = 8.0
    width: int = 640
    quality: float = 0.65
    max_inflight: int = 3

    def to_msg(self) -> dict:
        return {"type": "config", "fps": round(self.fps, 1), "width": self.width,
                "quality": round(self.quality, 2), "max_inflight": self.max_inflight}


class AdaptiveController:
    ADJUST_EVERY = 2.0

    def __init__(self, max_fps: float = 15.0, max_width: int = 960, min_fps: float = 2.0,
                 start: StreamConfig | None = None) -> None:
        self.max_fps, self.max_width, self.min_fps = max_fps, max_width, min_fps
        self.cfg = start or StreamConfig(fps=min(8.0, max_fps), width=min(640, max_width))
        self.good_streak = 0
        self.manual = False  # operator pinned settings from the dashboard

    def _step_width(self, direction: int) -> None:
        candidates = [w for w in WIDTHS if w <= self.max_width]
        i = min(range(len(candidates)), key=lambda k: abs(candidates[k] - self.cfg.width))
        i = max(0, min(len(candidates) - 1, i + direction))
        self.cfg.width = candidates[i]

    def update(self, *, net_latency_ms: float | None, rtt_ms: float | None, fps_in: float,
               fps_proc: float, inflight_lag: float, infer_ms: float | None) -> dict | None:
        """Returns a config message if the settings changed, else None."""
        if self.manual:
            return None
        before = (round(self.cfg.fps, 1), self.cfg.width, round(self.cfg.quality, 2))
        congested = ((net_latency_ms is not None and net_latency_ms > 600) or
                     (rtt_ms is not None and rtt_ms > 400) or inflight_lag > 0.8)
        if congested:
            self.good_streak = 0
            # cut what costs bandwidth first: quality, then resolution, then fps
            if self.cfg.quality > 0.45:
                self.cfg.quality = max(0.4, self.cfg.quality - 0.1)
            elif self.cfg.width > 480:
                self._step_width(-1)
            else:
                self.cfg.fps = max(self.min_fps, self.cfg.fps * 0.7)
        else:
            self.good_streak += 1
            if self.good_streak >= 3:  # ~6 s of healthy stream: probe upward one step
                self.good_streak = 0
                if self.cfg.fps < self.max_fps:
                    self.cfg.fps = min(self.max_fps, self.cfg.fps + 1)
                elif self.cfg.quality < 0.75:
                    self.cfg.quality = min(0.8, self.cfg.quality + 0.05)
                elif self.cfg.width < self.max_width:
                    self._step_width(+1)
        after = (round(self.cfg.fps, 1), self.cfg.width, round(self.cfg.quality, 2))
        return self.cfg.to_msg() if after != before else None

    def pin(self, fps: float | None = None, width: int | None = None, quality: float | None = None) -> dict:
        """Operator override from the dashboard; disables adaptation until unpin()."""
        self.manual = True
        if fps:
            self.cfg.fps = float(fps)
        if width:
            self.cfg.width = int(width)
        if quality:
            self.cfg.quality = float(quality)
        return self.cfg.to_msg()

    def unpin(self) -> None:
        self.manual = False
