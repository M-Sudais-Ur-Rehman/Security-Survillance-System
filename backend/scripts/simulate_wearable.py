"""Simulated wearable (IMU + GPS) for demos and testing without hardware.

Streams physically plausible accelerometer/gyroscope data and a GPS walk in real time over the
same WebSocket protocol as the phone page, following a scripted scenario.

  python scripts/simulate_wearable.py --token <device token> --insecure                  # default demo script
  python scripts/simulate_wearable.py --token T --scenario "walking:20,running:10,fall,lying:40"
  python scripts/simulate_wearable.py --token T --scenario patrol --route-east 300       # walk a 300 m line

Scenario steps: <activity>[:seconds] with activity in standing, sitting, lying, walking, running,
upstairs, downstairs, jumping, fall, sit_down_hard, phone_drop, sos, ok (answers a fall check).
Run several at once with different tokens to simulate a team.
"""
import argparse
import asyncio
import json
import math
import ssl
import sys
import time
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.sim.imu_synth import ImuSynth  # noqa: E402

DEMO = "standing:5,walking:30,running:10,walking:10,sit_down_hard,sitting:15,walking:10,fall,lying:15,ok,walking:20"
SPEED = {"walking": 1.4, "running": 3.2, "upstairs": 0.6, "downstairs": 0.7}


async def main(a):
    ctx = None
    if a.url.startswith("wss"):
        ctx = ssl.create_default_context()
        if a.insecure:
            ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    steps = (DEMO if a.scenario == "demo" else "walking:600" if a.scenario == "patrol" else a.scenario).split(",")
    kx = math.radians(1) * 6_371_008.8 * math.cos(math.radians(a.lat))
    ky = math.radians(1) * 6_371_008.8
    async with websockets.connect(f"{a.url}/ws/sensor?token={a.token}", ssl=ctx, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "ua": "simulate_wearable", "role": "wearable", "kind": "simulator",
                                  "acc_unit": "m/s2", "gyro_unit": "deg/s"}))
        synth = ImuSynth(seed=a.seed, hz=50.0)
        synth.t = time.time()
        pos = [0.0, 0.0]
        heading = 0.0
        pending_check = []

        async def reader():
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                if msg.get("type") == "fall_check":
                    pending_check.append(msg["event_id"])
                    print(f"  <- fall check for event {msg['event_id']} ({msg['seconds']} s)")
                elif msg.get("type") == "activity":
                    print(f"  <- activity {msg['activity']} ({msg['conf']:.0%}), steps {msg['steps']}", end="\r")

        rtask = asyncio.create_task(reader())
        for step in steps:
            name, _, secs = step.strip().partition(":")
            secs = float(secs or 1)
            print(f"\n-> {name} {secs:.0f}s" if name not in ("fall", "sit_down_hard", "phone_drop") else f"\n-> {name}")
            if name == "sos":
                await ws.send(json.dumps({"type": "sos", "source": "simulator"}))
                continue
            if name == "ok":
                await asyncio.sleep(1)
                for eid in pending_check:
                    await ws.send(json.dumps({"type": "fall_ok", "event_id": eid}))
                pending_check.clear()
                continue
            synth.t = max(synth.t, time.time())
            samples = synth.generate(name, secs)
            t_start, n = time.time(), len(samples)
            for i in range(0, n, 10):  # 5 batches/s at 50 Hz
                batch = samples[i:i + 10]
                await ws.send(json.dumps({"type": "imu", "samples": batch}))
                if i % 50 == 0:  # GPS at 1 Hz
                    v = SPEED.get(name, 0.0)
                    if a.route_east:  # walk back and forth on a line
                        heading = 0.0 if pos[0] < 1 else math.pi if pos[0] > a.route_east else heading
                    else:
                        heading += 0.03
                    pos[0] += v * math.cos(heading)
                    pos[1] += v * math.sin(heading)
                    await ws.send(json.dumps({"type": "gps", "lat": a.lat + pos[1] / ky, "lon": a.lon + pos[0] / kx,
                                              "accuracy": 6.0, "speed": v, "t": int(time.time() * 1000)}))
                await asyncio.sleep(max(0.0, t_start + (i + 10) / 50.0 - time.time()))
        rtask.cancel()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--token", required=True)
    p.add_argument("--url", default="wss://localhost:8000")
    p.add_argument("--scenario", default="demo")
    p.add_argument("--lat", type=float, default=33.6844)
    p.add_argument("--lon", type=float, default=73.0479)
    p.add_argument("--route-east", type=float, default=0.0, help="walk back and forth along a line this long (m)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--insecure", action="store_true", help="skip TLS verification (self-signed certs)")
    asyncio.run(main(p.parse_args()))
