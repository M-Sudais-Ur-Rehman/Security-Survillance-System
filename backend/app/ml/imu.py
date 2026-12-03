"""Wearable/phone IMU analysis: motion state + fall detection from DeviceMotion samples.

Sample format (from the sensor page): {"t": ms, "ax","ay","az": accelerationIncludingGravity m/s^2,
"gx","gy","gz": rotationRate deg/s}

Fall = free-fall (|a| < 0.5 g) followed within 1 s by an impact (|a| > 2.5 g).
Motion state from the standard deviation of |a| over the last 2 s.
"""
import math
from collections import deque

from .types import DetectedEvent

G = 9.81


class IMUAnalyzer:
    def __init__(self) -> None:
        self.buf: deque[tuple[float, float, float]] = deque(maxlen=400)  # (t_sec, |a|, |gyro|)
        self.freefall_at: float | None = None
        self.last_fall: float = 0.0
        self.state = "still"

    def add(self, samples: list[dict]) -> list[DetectedEvent]:
        events: list[DetectedEvent] = []
        for s in samples:
            t = s["t"] / 1000.0
            a = math.sqrt(s.get("ax", 0) ** 2 + s.get("ay", 0) ** 2 + s.get("az", 0) ** 2)
            g = math.sqrt(s.get("gx", 0) ** 2 + s.get("gy", 0) ** 2 + s.get("gz", 0) ** 2)
            self.buf.append((t, a, g))
            if a < 0.5 * G:
                self.freefall_at = t
            elif self.freefall_at and t - self.freefall_at < 1.0 and a > 2.5 * G and t - self.last_fall > 5:
                self.last_fall = t
                self.freefall_at = None
                events.append(DetectedEvent("imu", "fall", 0.85, data={"peak_g": round(a / G, 2)}))
        new_state = self.motion_state()
        if new_state != self.state:
            if new_state == "running":
                events.append(DetectedEvent("imu", "running", 0.7))
            self.state = new_state
        return events

    def motion_state(self) -> str:
        if not self.buf:
            return "still"
        t_end = self.buf[-1][0]
        mags = [a for t, a, _ in self.buf if t_end - t <= 2.0]
        if len(mags) < 5:
            return self.state
        mean = sum(mags) / len(mags)
        std = math.sqrt(sum((m - mean) ** 2 for m in mags) / len(mags))
        if std > 6.0:
            return "running"
        if std > 1.5:
            return "walking"
        return "still"

    def latest(self) -> tuple[float, float]:
        return (self.buf[-1][1], self.buf[-1][2]) if self.buf else (0.0, 0.0)
