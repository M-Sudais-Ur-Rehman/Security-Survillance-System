"""Live camera health monitor (command line): logs in like a dashboard and prints, per camera,
state, input/analysed fps, end-to-end latency, drops, reconnects, people / faces seen.

  python scripts/camera_check.py --url https://localhost:8000 --insecure --seconds 30
"""
import argparse
import asyncio
import json
import ssl
import time
import urllib.request
from collections import defaultdict

import websockets


def login(base: str, user: str, pw: str, ctx) -> str:
    data = f"username={user}&password={pw}".encode()
    req = urllib.request.Request(f"{base}/api/auth/login", data=data,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, context=ctx) as r:
        return json.load(r)["access_token"]


async def main(a) -> dict:
    ctx = ssl.create_default_context()
    if a.insecure:
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    tok = login(a.url, a.user, a.password, ctx if a.url.startswith("https") else None)
    ws_url = a.url.replace("http", "ws", 1) + f"/ws/dashboard?token={tok}"
    frames = defaultdict(int)
    people = defaultdict(set)
    faces = defaultdict(int)
    names = defaultdict(set)
    health: dict[int, dict] = {}
    events = []
    t_end = time.time() + a.seconds
    async with websockets.connect(ws_url, ssl=ctx if ws_url.startswith("wss") else None, max_size=None) as ws:
        last_print = 0.0
        while time.time() < t_end:
            try:
                m = json.loads(await asyncio.wait_for(ws.recv(), 1.0))
            except asyncio.TimeoutError:
                continue
            if m["type"] == "frame":
                d = m["device_id"]
                frames[d] += 1
                for det in m["detections"]:
                    people[d].add(det["track_id"])
                    if det.get("face_bbox"):
                        faces[d] += 1
                    if det.get("person_name"):
                        names[d].add(det["person_name"])
            elif m["type"] == "camera_health":
                health[m["device_id"]] = m
            elif m["type"] in ("event", "alert"):
                events.append(m["event"])
            if time.time() - last_print > a.every:
                last_print = time.time()
                for d, h in sorted(health.items()):
                    print(f"[{time.strftime('%H:%M:%S')}] cam {d} {h.get('name', '')[:14]:14} {h['state']:8} "
                          f"in {h['fps_in']:>4} fps  proc {h['fps_proc']:>4} fps  lat {h['latency_ms']} ms  "
                          f"infer {h['infer_ms']} ms  drop {h['dropped']}  reconn {h['reconnects']}  "
                          f"{h['width']}x{h['height']}  light {h['brightness']}  {','.join(h['problems'])}")
    summary = {d: {"frames_to_dashboard": frames[d], "unique_tracks": len(people[d]), "face_boxes": faces[d],
                   "identified": sorted(names[d]), "state": health.get(d, {}).get("state"),
                   "fps_in": health.get(d, {}).get("fps_in"), "fps_proc": health.get(d, {}).get("fps_proc"),
                   "latency_ms": health.get(d, {}).get("latency_ms"), "reconnects": health.get(d, {}).get("reconnects"),
                   "timings_ms": health.get(d, {}).get("timings_ms")} for d in sorted(set(frames) | set(health))}
    print(json.dumps({"cameras": summary, "events": [(e.get("event_type"), e.get("device_id")) for e in events][:30]}, indent=1))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="https://localhost:8000")
    p.add_argument("--user", default="admin")
    p.add_argument("--password", default="admin123")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--every", type=float, default=5)
    p.add_argument("--insecure", action="store_true")
    asyncio.run(main(p.parse_args()))
