# Camera pipeline: sources, streaming, detection, health

This document covers how video gets from a camera to the detectors and the dashboard, and how the
system keeps that path working when networks, phones and models misbehave.

## 1. Camera sources

| Kind  | Source string example                                   | Who connects        |
|-------|---------------------------------------------------------|---------------------|
| phone | (none) open the sensor link / scan the QR code          | phone → server (WSS)|
| usb   | `0`, `1`, `usb:0`                                       | server opens it     |
| rtsp  | `rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101` | server opens it  |
| http  | `http://192.168.1.30:8080/video` (MJPEG, HLS, MPEG-TS)  | server opens it     |
| file  | `C:/clips/demo.mp4` (looped at native speed, for demos) | server opens it     |

Add cameras on the dashboard **Devices** page (use **Test** first: it grabs one frame and shows a
preview). The API is `POST /api/devices {"name","kind","source"}`; `GET /api/devices/probe-usb`
lists webcams on the server. Credentials in RTSP URLs are hidden in API output and logs.

Pulled sources (`app/camera/sources.py`) run one reader thread each:
- RTSP over TCP with 5 s socket timeouts (UDP smears frames on Wi-Fi).
- Reads continuously so driver and network buffers never add latency, but hands on at most
  `LIVE_FPS` frames per second (newest wins).
- Reconnects with exponential backoff (1 s → 30 s) on open or read failure.
- A watchdog restarts a hung reader if no frame arrives for 6 s.

## 2. Phone streaming protocol

The phone page (`sensor-client/`) sends each frame as a binary WebSocket message:
`"SSF1" | uint32 seq | float64 capture_ms | JPEG` (`app/camera/protocol.py`).

| Mechanism | What it fixes |
|---|---|
| Server `ack` per frame; phone keeps ≤ `max_inflight` (3) un-acked frames | Frames no longer pile up in Wi-Fi buffers (the cause of the old lag and freezes) |
| Server-driven `config` (AIMD on latency, RTT and phone blocking) | Lowers quality, then resolution, then fps on a weak link, and probes back up when healthy |
| Auto-reconnect with backoff and jitter, `online` event, 8 s dead-link timer | Phone switching Wi-Fi, server restart, laptop sleep |
| JSON queue replayed after reconnect (600 msgs) | No GPS/IMU gaps after short drops (frames are never queued) |
| One connection per device token (close 4409 to the old one) | Half-open sockets after a network switch no longer kill the new stream |
| Pipeline kept for `STREAM_GRACE_SECONDS` (30 s) after a disconnect | Track IDs, identities and recordings survive a page reload |
| Server `sping` ↔ phone `spong` | RTT and phone clock offset, so latency is measured capture → analysed |
| Wake lock, re-acquired on visibility change; frozen-camera watchdog | Screen sleeping, camera taken by another app, track ended |
| JPEG encoding in a worker (OffscreenCanvas), `<canvas>` fallback | UI stays responsive at 15 fps |

Phone options: camera picker (all lenses), 480p/720p/1080p capture, rotation, max fps, torch,
and auto-start. The page warns when it is opened over plain HTTP, where browsers block the camera.

**Phone link and localhost:** `GET /api/server-info` returns the LAN address. The Devices page
builds phone links and QR codes from it, so a dashboard opened on `localhost` still gives phones a
working link. Set `PUBLIC_HOST=192.168.1.20:8000` to override it.

## 3. Processing path (`app/services/pipeline.py`)

```
every frame ─► recorder (pre-event ring buffer, real-time MP4 retiming)
            ─► live view to dashboards (≤ LIVE_FPS, carries the newest detections)
            ─► 1-slot mailbox ─► analysis (≤ PROCESS_FPS, INFERENCE_SLOTS shared across cameras)
                 measure brightness/sharpness ─► low-light enhancement (detector input only)
                 ─► YOLO11-pose + BoT-SORT ─► actions ─► FaceStage ─► interactions/anomalies
                 ─► frame_hooks (fusion etc.) ─► events/alerts
```

- The live view no longer waits for the model. On CPU the dashboard showed only 2 fps before;
  it now shows the camera rate, and boxes update at the analysis rate.
- The dashboard hub has a sender per client. Each client gets only the latest frame per camera,
  and a slow browser tab is dropped instead of stalling everyone.
- Recordings are retimed to a constant `RECORD_FPS`, so clips play in real time.

## 4. Detection and tracking

- **Runtime** (`POSE_RUNTIME=auto`):
  - PyTorch on CUDA.
  - **DirectML** (ONNX Runtime) on AMD or Intel GPUs when `onnxruntime-directml` is installed. This
    covers the RX 6600 on the research PC. Ultralytics only knows CUDA and CPU, so the DirectML
    provider is injected when the session is created.
  - **OpenVINO** on CPU. It is auto-exported once on first start. yolo11n-pose took 22 ms per
    frame vs 55 ms on PyTorch in our tests.
- **Tracker** (`TRACKER=botsort`): BoT-SORT with camera-motion compensation (handheld phones) and
  native re-ID from the detector's own features on PyTorch. The lost-track buffer is sized in
  seconds, so it behaves the same at 2 or 20 analysed fps. `lap` is required.
- **Low light:** below a mean luma of 70 (with hysteresis), the detector input gets adaptive gamma
  and CLAHE, plus denoising when very dark. Recorded footage is never altered.

## 5. Face recognition (`app/ml/face.py`, `app/ml/face_stage.py`)

- **Models:** SCRFD + ArcFace through ONNX Runtime.
  - `buffalo_s` (fast, CPU) or `buffalo_l` (accurate, GPU). `FACE_PACK=auto` picks one.
  - The OpenCV YuNet + SFace models remain as a fallback.
- **Measured on public test clips:**

  | Model     | Same-person min similarity | Different-person max similarity | Result |
  |-----------|----------------------------|----------------------------------|--------|
  | SFace     | 0.27                       | 0.35                             | Classes overlap, which explains the wrong IDs |
  | buffalo_s | 0.48                       | 0.09                             | Clean separation |
  | buffalo_l | 0.67                       | 0.03                             | Clean separation |

- **Whole-frame face detection:** close-up faces whose body is out of frame become face-only
  tracks (dashed box). When the person steps back, their identity carries over to the body track.
- **Quality gate before matching:** detector score, minimum face size, sharpness, exposure and head
  yaw. Rejected faces are never matched.
- **Temporal voting per track:**
  - An identity needs 2 consistent matches above threshold, or 1 very strong match.
  - It also needs a margin over the runner-up.
  - It is re-verified every 10 frames and dropped if the evidence turns.
- **Enrollment** rejects bad photos and says why. Embeddings from another model are re-computed
  from the stored photos at startup, so switching models needs no re-enrollment.
- **License:** the InsightFace packs are for non-commercial research. For a commercial deployment,
  use a licensed ArcFace-compatible ONNX model (112×112 input, 512-d output) with the same code.

## 6. Tamper detection, privacy and cross-camera re-ID

**Tamper detection** (`app/camera/tamper.py`, `TAMPER_DETECTION=true`). Each camera learns a
reference view of its scene, as a 64×48 thumbnail with a contrast-normalised detail level. An event
is raised when a condition lasts 4 s:

| Event | Meaning |
|---|---|
| `covered` | The image is uniform and the scene structure is gone |
| `defocused` | Detail collapsed while the layout is still there |
| `moved` | The view no longer matches the reference |
| `cleared` | The camera is back to normal |

- A "moved" camera that stays in its new position is re-learned after 30 s.
- Phones only check covered and defocused, because handheld phones move all the time.
- Tamper alerts are on by default (covered and moved are high, defocused is medium), and the
  health badge turns red.
- Tested on 6 public clips: no false alarms, including a simulated nightfall. All three tamper
  types were caught within 6 s.

**Privacy** (`app/camera/privacy.py`). Set it per camera on Devices → **Privacy**, or with
`PUT /api/devices/{id}/privacy`.
- **Zones** are polygons, blacked out in the live view, recordings and snapshots, and ignored by
  the detectors.
- **Face blur** (`off` / `unknown` / `all`) pixelates faces in everything that leaves the analysis
  stage. Recognition still runs on the original frame, so watch-list matches keep working.

**Cross-camera re-ID** (`app/ml/reid.py`, `REID_ENABLED=true`).
- Every person whose face has been seen gets a global ID (`G12`). The ID links their tracks
  across cameras and across re-entries.
- Each link raises a `reid/seen_again` event with the previous camera and the time gap.
  `GET /api/reid/recent` returns everyone with their sightings (where and how long).
- Cues, strongest first:
  1. Enrolled identity.
  2. The track-averaged ArcFace embedding of unknown faces (threshold 0.45 plus a margin).
  3. An optional body re-ID network: drop an OSNet/LMBN ONNX model (input 256×128) at
     `models/reid.onnx`.
- Generic ImageNet features and colour histograms were measured on the same clips and rejected:
  they rated different people in one scene as more similar than the same person over time.
- In a two-phone test the woman was linked from camera 1 to camera 2 (similarity 0.83), the man
  got his own ID, and unrelated clips produced no links.

**Low light**: if a phone's scene stays dark for 5 s and the phone has a flashlight, the server
asks it to switch the flashlight on. The phone page has an option to turn this off.

## 7. Health and monitoring

Each camera has `StreamStats` (`app/camera/stats.py`):
- `state`: ok / degraded / stalled / offline
- `problems`: low_fps, high_latency, low_light, blurry
- frame rates in and analysed, kb/s, end-to-end and network latency, model time, RTT
- drops, reconnects, last error, resolution, brightness

These are broadcast as `camera_health` about once a second and served by
`GET /api/cameras/health` and `GET /api/devices/{id}/health`. The dashboard shows a badge per tile
and per device.

Tools:
- `scripts/camera_check.py`: live health monitor in the terminal.
- `scripts/bench_pipeline.py`: offline speed and tracking benchmark on any clip (`--dark 0.2` simulates night).
- `scripts/simulate_phone.py`: one or more fake phones with the real protocol; falls back to a test pattern.
- `scripts/export_models.py`: manual OpenVINO, ONNX or TensorRT export.

## 8. Tuning cheat-sheet

| Machine | Settings |
|---|---|
| CPU laptop | `POSE_RUNTIME=auto` (OpenVINO), `yolo11n-pose`, `FACE_PACK=buffalo_s`, `INFERENCE_SLOTS=1`, `PROCESS_FPS=10` |
| AMD GPU (RX 6600) | `pip install onnxruntime-directml`, `INFERENCE_DEVICE=dml`, `POSE_MODEL=yolo11s-pose.pt`, `FACE_PACK=buffalo_l`, `INFERENCE_SLOTS=2` |
| NVIDIA GPU | `INFERENCE_DEVICE=cuda`, `POSE_MODEL=yolo11s-pose.pt`, `POSE_HALF=true`, `FACE_PACK=buffalo_l`, `INFERENCE_SLOTS=3` |
