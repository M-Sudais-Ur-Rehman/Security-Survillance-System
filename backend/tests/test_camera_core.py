import time

import cv2
import numpy as np
import pytest

from app.camera.adaptive import AdaptiveController
from app.camera.enhance import LowLightEnhancer, measure
from app.camera.protocol import BadFrame, build_frame, parse_frame
from app.camera.sources import parse_source, redact
from app.camera.stats import StreamStats
from app.ml.face import IdentityVoter, estimate_yaw
from app.services.pipeline import jpeg_size


def _jpeg(w=64, h=48):
    return cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))[1].tobytes()


def test_frame_header_roundtrip():
    jpeg = _jpeg()
    pkt = parse_frame(build_frame(jpeg, 42, 1234.5))
    assert (pkt.seq, pkt.t_capture_ms, pkt.jpeg) == (42, 1234.5, jpeg)


def test_bare_jpeg_and_garbage():
    assert parse_frame(_jpeg()).seq is None
    with pytest.raises(BadFrame):
        parse_frame(b"hello world, not a frame")


def test_jpeg_size_without_decoding():
    assert jpeg_size(_jpeg(320, 180)) == (320, 180)


def test_parse_source_kinds():
    assert parse_source("0").kind == "usb"
    assert parse_source("usb:2").target == 2
    assert parse_source("rtsp://a:b@10.0.0.5/s").kind == "rtsp"
    assert parse_source("http://x/video").kind == "http"
    assert parse_source("C:/clips/a.mp4").kind == "file"
    assert redact("rtsp://admin:secret@10.0.0.5/s") == "rtsp://admin:***@10.0.0.5/s"


def test_stats_states():
    s = StreamStats(1, target_fps=10)
    assert s.state() == "offline"
    s.on_connect()
    now = time.time()
    for i in range(20):
        s.on_frame(1000, now=now - 1 + i * 0.05)
    assert s.state() == "ok"
    s.last_frame_at = time.time() - 10
    assert s.state() == "stalled"
    s.on_disconnect("x")
    s.on_connect()
    assert s.reconnects == 1


def test_clock_offset_from_pong():
    s = StreamStats(1)
    t_sent = time.time() * 1000 - 100          # we pinged 100 ms ago
    phone_clock = t_sent + 50 - 5000            # phone clock is 5 s behind
    s.on_pong(t_sent, phone_clock)
    assert abs(s.clock_offset_ms - 5000) < 20
    assert 90 <= s.rtt_ms <= 150


def test_adaptive_backs_off_then_recovers():
    c = AdaptiveController(max_fps=15, max_width=960)
    start = c.cfg.fps, c.cfg.width, c.cfg.quality
    for _ in range(6):
        c.update(net_latency_ms=1500, rtt_ms=500, fps_in=5, fps_proc=5, inflight_lag=0.9, infer_ms=50)
    assert (c.cfg.quality, c.cfg.width) < (start[2], start[1]) or c.cfg.fps < start[0]
    low = c.cfg.fps
    for _ in range(30):
        c.update(net_latency_ms=50, rtt_ms=20, fps_in=c.cfg.fps, fps_proc=c.cfg.fps, inflight_lag=0, infer_ms=50)
    assert c.cfg.fps >= low and c.cfg.fps <= 15
    msg = c.pin(fps=5, width=480)
    assert msg["fps"] == 5 and c.update(net_latency_ms=5000, rtt_ms=5000, fps_in=0, fps_proc=0, inflight_lag=1, infer_ms=1) is None


def test_low_light_enhancer_hysteresis():
    dark = np.full((120, 160, 3), 25, np.uint8)
    b, _ = measure(dark)
    e = LowLightEnhancer(70, 85)
    out, on = e(dark, b)
    assert on and measure(out)[0] > b + 30
    _, on = e(dark, 78)   # between thresholds: stays on
    assert on
    _, on = e(dark, 100)
    assert not on


def test_yaw_estimate():
    frontal = np.array([[38, 52], [74, 52], [56, 72], [42, 92], [70, 92]], np.float32)
    turned = frontal.copy()
    turned[2, 0] = 72
    assert abs(estimate_yaw(frontal)) < 5
    assert abs(estimate_yaw(turned)) > 40


def test_identity_voter_needs_consistent_evidence():
    v = IdentityVoter(threshold=0.4)
    ident, new = v.add(7, [(1, "Alice", 0.45), (2, "Bob", 0.2)], 1)
    assert ident is None and not new            # one weak match is not enough
    ident, new = v.add(7, [(1, "Alice", 0.47), (2, "Bob", 0.25)], 2)
    assert ident[0] == 1 and new
    v2 = IdentityVoter(threshold=0.4)
    ident, _ = v2.add(8, [(1, "Alice", 0.58)], 1)  # one very strong match is enough
    assert ident[0] == 1
    v3 = IdentityVoter(threshold=0.4)
    for i in range(4):  # ambiguous between two people -> no identity
        ident, _ = v3.add(9, [(1, "Alice", 0.45), (2, "Bob", 0.44)], i)
    assert ident is None
