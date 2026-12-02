"""Fake phone for testing without a real device: streams a webcam or video file + fake GPS/IMU.

  python scripts/simulate_phone.py --token <device token> [--source 0 | --source video.mp4] [--url wss://localhost:8000]
"""
import argparse
import asyncio
import json
import math
import ssl
import time

import cv2
import websockets


async def main(args):
    ctx = ssl.create_default_context()
    if args.insecure:
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    uri = f"{args.url}/ws/sensor?token={args.token}"
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    async with websockets.connect(uri, ssl=ctx if uri.startswith("wss") else None, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "ua": "simulator"}))
        t0, lat0, lon0 = time.time(), 33.6844, 73.0479
        while True:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
            await ws.send(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes())
            t = time.time() - t0
            ms = int(time.time() * 1000)
            await ws.send(json.dumps({"type": "imu", "samples": [
                {"t": ms, "ax": 0.3 * math.sin(t * 6), "ay": 9.81, "az": 0.2, "gx": 5, "gy": 2, "gz": 1}]}))
            if int(t * args.fps) % args.fps == 0:
                await ws.send(json.dumps({"type": "gps", "lat": lat0 + 0.0003 * math.sin(t / 20),
                                          "lon": lon0 + 0.0003 * math.cos(t / 20), "accuracy": 8, "t": ms}))
            await asyncio.sleep(1 / args.fps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--token", required=True)
    p.add_argument("--source", default="0")
    p.add_argument("--url", default="wss://localhost:8000")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--insecure", action="store_true", help="skip TLS verification (self-signed certs)")
    asyncio.run(main(p.parse_args()))
