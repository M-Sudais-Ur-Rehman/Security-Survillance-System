"""Fake phone(s) for testing without a real device: streams a webcam, video file, RTSP URL or a
synthetic test pattern + fake GPS/IMU, using the same protocol as the phone page
(SSF1 frame header, ack-based flow control, adaptive config, auto-reconnect).

  python scripts/simulate_phone.py --token <device token> [--source 0 | video.mp4 | rtsp://... | synthetic]
                                   [--url wss://localhost:8000] [--insecure] [--fps 8]

If the source cannot be opened (no webcam, bad path) it falls back to a synthetic pattern instead
of hanging. Several tokens can be given to simulate several phones at once.
"""
import argparse
import asyncio
import json
import math
import ssl
import struct
import time

import cv2
import numpy as np
import websockets

HEADER = struct.Struct("<4sId")


class Source:
    def __init__(self, spec: str) -> None:
        self.cap = None
        self.t0 = time.time()
        if spec != "synthetic":
            target = int(spec) if spec.isdigit() else spec
            cap = cv2.VideoCapture(target)
            if cap.isOpened() and cap.read()[0]:
                self.cap = cap
            else:
                print(f"[sim] cannot open source {spec!r}: using a synthetic test pattern")
                cap.release()

    def read(self) -> np.ndarray:
        if self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if ok:
                return frame
        t = time.time() - self.t0
        img = np.full((480, 640, 3), 40, np.uint8)
        x = int(320 + 200 * math.sin(t))
        cv2.circle(img, (x, 240), 40, (0, 200, 255), -1)
        cv2.putText(img, time.strftime("%H:%M:%S"), (20, 460), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        return img


async def run_phone(args, token: str) -> None:
    ctx = ssl.create_default_context()
    if args.insecure:
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    uri = f"{args.url}/ws/sensor?token={token}"
    src = Source(args.source)
    cfg = {"fps": args.fps, "width": 640, "quality": 0.65, "max_inflight": 3}
    backoff, seq = 1.0, 0
    lat0, lon0, t0 = 33.6844, 73.0479, time.time()
    while True:
        try:
            async with websockets.connect(uri, ssl=ctx if uri.startswith("wss") else None, max_size=None,
                                          open_timeout=10, ping_interval=None) as ws:
                print(f"[sim {token[:6]}] connected")
                backoff = 1.0
                inflight: dict[int, float] = {}
                await ws.send(json.dumps({"type": "hello", "proto": 2, "ua": "simulator", "camera": {"label": args.source}}))

                async def reader():
                    async for raw in ws:
                        if isinstance(raw, bytes):
                            continue
                        msg = json.loads(raw)
                        if msg["type"] == "ack":
                            for s in [s for s in inflight if s <= msg["seq"]]:
                                inflight.pop(s, None)
                        elif msg["type"] == "config":
                            cfg.update({k: v for k, v in msg.items() if k != "type"})
                            print(f"[sim {token[:6]}] config {cfg}")
                        elif msg["type"] == "sping":
                            await ws.send(json.dumps({"type": "spong", "t": msg["t"], "pt": time.time() * 1000}))

                rtask = asyncio.create_task(reader())
                last_gps = 0.0
                try:
                    while not rtask.done():
                        start = time.time()
                        now = time.time()
                        for s in [s for s, t in inflight.items() if now - t > 5]:
                            inflight.pop(s)
                        if len(inflight) < cfg["max_inflight"]:
                            frame = src.read()
                            w = int(cfg["width"])
                            if frame.shape[1] > w:
                                frame = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])))
                            jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["quality"] * 100)])[1].tobytes()
                            seq = (seq + 1) & 0xFFFFFFFF
                            await ws.send(HEADER.pack(b"SSF1", seq, time.time() * 1000) + jpeg)
                            inflight[seq] = time.time()
                        elif src.cap is not None:
                            src.cap.grab()  # keep video files in real time while blocked
                        t = time.time() - t0
                        ms = int(time.time() * 1000)
                        await ws.send(json.dumps({"type": "imu", "samples": [
                            {"t": ms, "ax": 0.3 * math.sin(t * 6), "ay": 9.81, "az": 0.2, "gx": 5, "gy": 2, "gz": 1}]}))
                        if now - last_gps >= 1.0:
                            last_gps = now
                            await ws.send(json.dumps({"type": "gps", "lat": lat0 + 0.0003 * math.sin(t / 20),
                                                      "lon": lon0 + 0.0003 * math.cos(t / 20), "accuracy": 8, "t": ms}))
                        await asyncio.sleep(max(0.0, 1.0 / float(cfg["fps"]) - (time.time() - start)))
                finally:
                    rtask.cancel()
        except Exception as e:  # noqa: BLE001 - keep retrying whatever happened
            print(f"[sim {token[:6]}] disconnected ({type(e).__name__}: {e}); retry in {backoff:.0f}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 15)


async def main(args):
    await asyncio.gather(*(run_phone(args, t) for t in args.token))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--token", required=True, nargs="+", help="one or more device tokens")
    p.add_argument("--source", default="0", help="webcam index, video file, URL, or 'synthetic'")
    p.add_argument("--url", default="wss://localhost:8000")
    p.add_argument("--fps", type=float, default=8)
    p.add_argument("--insecure", action="store_true", help="skip TLS verification (self-signed certs)")
    try:
        asyncio.run(main(p.parse_args()))
    except KeyboardInterrupt:
        pass
