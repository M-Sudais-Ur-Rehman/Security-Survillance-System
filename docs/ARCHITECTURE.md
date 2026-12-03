# Security Surveillance System: Architecture

A multi-sensor surveillance system built from three kinds of sensing:

1. **Camera** for human detection, pose, actions, interactions, anomalies and face recognition
2. **GPS** for live location on a map and geofence alerts
3. **Wearable IMU** (gyroscope and accelerometer) for the wearer's motion state and fall detection

Ordinary **smartphones are the sensor nodes**. A phone opens a web page served by the laptop and streams
all three sensors over one secure WebSocket. The **laptop is the server**: it runs the ML pipeline, stores
events and footage, and hosts the **web command center** that operators log in to.

---

## 1. Component diagram

```mermaid
flowchart LR
  subgraph Phones["Sensor nodes (1..N phones)"]
    P1["Sensor page<br/>sensor-client/<br/>getUserMedia · Geolocation · DeviceMotion"]
  end

  subgraph Laptop["Laptop server (Windows, Python 3.12)"]
    direction TB
    WSS["/ws/sensor<br/>sensor WebSocket"]
    subgraph Pipe["Per-device pipeline (services/pipeline.py)"]
      direction TB
      POSE["PoseTracker<br/>YOLO11-pose + ByteTrack"]
      ACT["ActionRecognizer<br/>pose rules"]
      FACE["FaceRecognizer<br/>YuNet + SFace"]
      INT["InteractionDetector"]
      ANO["AnomalyDetector"]
      IMU["IMUAnalyzer<br/>fall / motion state"]
      GEO["Geofence check"]
    end
    EVT["EventService<br/>dedupe · rules · alerts"]
    REC["Recorder<br/>ring buffer → H.264 MP4"]
    DB[("SQLite / Postgres")]
    FS[("data/<br/>recordings · snapshots · faces")]
    API["REST API /api/*<br/>JWT auth + roles"]
    HUB["/ws/dashboard<br/>live fan-out"]
  end

  subgraph Browser["Command center (React, any browser)"]
    UI["Login · Live grid · Map · Alerts<br/>Recordings · Persons · Rules · Devices · Users"]
  end

  P1 -- "JPEG frames (binary)<br/>GPS + IMU (JSON)" --> WSS
  WSS --> Pipe
  POSE --> ACT --> INT & ANO
  POSE --> FACE
  Pipe --> EVT
  EVT --> REC
  EVT --> DB
  REC --> FS
  REC --> DB
  EVT --> HUB
  Pipe -- "frames + detections, GPS, IMU" --> HUB
  HUB -- "WebSocket JSON" --> UI
  UI -- "HTTPS REST" --> API
  API --> DB
  API --> FS
```

| Component | Folder | Responsibility |
|---|---|---|
| Sensor page | `sensor-client/` | Runs on the phone. Captures camera (JPEG via canvas), GPS (`watchPosition`), IMU (`devicemotion`), and streams them. Handles the iOS motion permission, wake lock, reconnects and backpressure. |
| Backend | `backend/app/` | FastAPI app: REST API, two WebSockets, auth, DB, pipelines, recording. |
| ML modules | `backend/app/ml/` | Independent, testable detectors. Each one degrades gracefully if its model is missing. |
| Dashboard | `dashboard/` | React + Vite + TypeScript command center. |
| Scripts | `backend/scripts/` | Model download, mkcert certificates, phone simulator. |

## 2. Data flow

```mermaid
sequenceDiagram
  participant Ph as Phone (sensor page)
  participant WS as /ws/sensor
  participant PL as DevicePipeline
  participant EV as EventService
  participant RC as Recorder
  participant DB as DB + files
  participant HB as DashboardHub
  participant UI as Dashboard

  Ph->>WS: connect ?token=<device token>
  WS-->>Ph: {"type":"config","fps":8,...}
  loop every 125 ms
    Ph->>WS: JPEG frame (binary)
    WS->>PL: on_frame() → latest-frame slot + recorder ring buffer
  end
  loop 5 Hz
    Ph->>WS: {"type":"imu","samples":[...]}
    WS->>PL: IMUAnalyzer → motion state, fall?
    PL->>HB: {"type":"imu",...}
  end
  Ph->>WS: {"type":"gps",...} (on change)
  WS->>PL: geofence check
  PL->>HB: {"type":"gps",...}
  loop at PROCESS_FPS (default 10)
    PL->>PL: pose+track → actions → face → interactions → anomalies
    PL->>HB: {"type":"frame", jpeg, detections}
    PL->>EV: DetectedEvent[]
    EV->>EV: cooldown dedupe, match AlertRules
    EV->>RC: start("event") if alert (5 s pre + 10 s post)
    EV->>DB: Event row + snapshot JPEG
    EV->>HB: {"type":"alert"|"event",...}
  end
  HB-->>UI: live updates
  UI->>DB: REST: search events, play recordings, enroll persons, manage rules
```

Key design decisions:

* **Latest-frame-wins.** Frames go into a one-slot mailbox. If the model is slower than the camera, old frames
  are dropped rather than queued, so the live view never lags further and further behind.
* **The recorder sees every frame; ML sees a subset.** Recordings stay smooth even when ML runs at 5 fps.
* **ML runs in a worker thread** (`asyncio.to_thread`), so the WebSocket loop stays responsive.
* **One pipeline per phone** with its own tracker state. Multiple phones work out of the box; the laptop's
  CPU or GPU is the limit (about 2 to 3 phones on CPU at 5 fps with `yolo11n-pose`, more with a CUDA GPU).
* **Same origin for the phone page and the WebSocket** (`https://<laptop-ip>:8000/sensor/` and `wss://…/ws/sensor`),
  so a single certificate covers both.

## 3. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Phone | Plain HTML/JS page, no install | Works on Android and iOS browsers. Camera, GPS and motion APIs need HTTPS. |
| Transport | WebSocket (binary JPEG + JSON) | Simple, low latency, one connection per phone. |
| HTTPS | **mkcert** cert for the laptop's LAN IP (or **ngrok** tunnel) | Browsers only expose sensors in a secure context. |
| Backend | Python 3.12, FastAPI, Uvicorn | Async WebSockets plus the Python ML ecosystem. |
| Detection + tracking | **Ultralytics YOLO11n-pose** + ByteTrack | One pass gives person boxes, 17 keypoints for every person, and stable track IDs. |
| Pose / actions | Learned **ST-GCN** / gradient-boosting classifiers on 2 s keypoint windows, per person and per pair, retrained from operator feedback (`ml/learning/`, see [ACTION_LEARNING.md](ACTION_LEARNING.md)); keypoint rules (`ml/actions.py`) stay as the v0 fallback | Rules confused sitting/standing and punching/loitering in live tests; a learned model improves with every correction. |
| Face recognition | OpenCV **YuNet** (detect) + **SFace** (embed) | ONNX models shipped with `opencv-python`; no dlib build problems on Windows. |
| DB | SQLAlchemy 2 + **SQLite** (switch to Postgres via `DATABASE_URL`) | Zero setup. |
| Video storage | MP4 H.264 via `imageio-ffmpeg` (bundled ffmpeg) | Plays directly in the browser's `<video>` tag and supports seeking. |
| Auth | JWT (PyJWT) + bcrypt, roles admin / operator / viewer | Stateless and simple. |
| Dashboard | React 18, Vite, TypeScript, react-router, **Leaflet** (OpenStreetMap), **Recharts** | Fast dev server; free maps. |

> **Note on MediaPipe:** the original plan said MediaPipe for pose. MediaPipe's Python pose solution tracks only
> one person per image, so this design uses YOLO11-pose, which covers multiple people and gives the track IDs
> that interaction and anomaly detection need. MediaPipe can still be added later for hand or face mesh if wanted.

## 4. API and message formats

### 4.1 REST (all JSON, `Authorization: Bearer <JWT>`; media URLs also accept `?token=`)

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/api/auth/login` (form: username, password) | any | Returns `{access_token, user}` |
| GET | `/api/auth/me` | viewer | Current user |
| GET/POST | `/api/auth/users` | admin | List and create users |
| GET/POST | `/api/devices` | viewer / admin | List and register phones (returns a pairing token) |
| DELETE | `/api/devices/{id}` | admin | Remove a phone |
| GET | `/api/devices/{id}/track?since=` | viewer | GPS trail and IMU history (1 Hz) |
| GET | `/api/events?device_id&category&type&person_id&alert&unacknowledged&since&until&limit` | viewer | Search events and alerts |
| POST | `/api/events/{id}/ack` | operator | Acknowledge an alert |
| GET | `/api/events/{id}/snapshot` | viewer | JPEG at the moment of the event |
| GET/POST/DELETE | `/api/rules` | operator | Alert rules (specific person, action, anomaly, interaction, geofence) |
| GET/POST/DELETE | `/api/geofences` | operator | Polygons `[[lat, lon], …]` |
| GET | `/api/recordings?device_id&trigger&since&until` | viewer | List recordings |
| GET | `/api/recordings/{id}/video` | viewer | MP4 with range requests (seekable) |
| GET/POST | `/api/persons` (multipart: name, category, photos[]) | operator | Enroll a person for face recognition |
| GET | `/api/persons/{id}/photo` | viewer | Enrolment photo |
| GET | `/api/health` | none | Shows whether the ML models are loaded |

Interactive docs: `https://<laptop>:8000/docs`.

### 4.2 Phone → server: `wss://<laptop>:8000/ws/sensor?token=<device token>`

Binary message: **one JPEG frame** (default 640 px wide, quality 0.6, 8 fps).

Text messages (JSON):

```jsonc
{"type": "hello", "ua": "Mozilla/5.0 …", "camera": true, "gps": true, "imu": true}
{"type": "gps", "lat": 33.6844, "lon": 73.0479, "accuracy": 8.5, "speed": 1.2, "heading": 90, "altitude": 540, "t": 1764690000000}
{"type": "imu", "samples": [
  {"t": 1764690000000, "ax": 0.1, "ay": 9.7, "az": 0.4, "gx": 2.0, "gy": -1.1, "gz": 0.3}
]}  // accelerationIncludingGravity m/s², rotationRate °/s, batched every 200 ms
{"type": "ping", "t": 1764690000000}
```

Server → phone: `{"type":"config","fps":8,"quality":0.6,"width":640}` and `{"type":"pong","t":…}`.
Close code `4401` means the device token is invalid.

### 4.3 Server → dashboard: `wss://<laptop>:8000/ws/dashboard?token=<JWT>`

```jsonc
{"type": "hello", "user": "admin", "online_devices": [1, 2]}
{"type": "device_status", "device_id": 1, "name": "Gate phone", "online": true}
{"type": "frame", "device_id": 1, "ts": 1764690000.12, "jpeg": "<base64>", "width": 640, "height": 480,
 "recording": false, "latency_ms": 85,
 "detections": [{"track_id": 7, "bbox": [0.31, 0.12, 0.52, 0.94], "conf": 0.88, "action": "walking",
                 "person_id": 3, "person_name": "Ali", "keypoints": [[0.41, 0.15, 0.98], …17]}]}
                 // all coordinates normalised to 0..1
{"type": "gps", "device_id": 1, "lat": …, "lon": …, "accuracy": …, "t": …}
{"type": "imu", "device_id": 1, "acc": 9.81, "gyro": 4.2, "state": "walking"}
{"type": "alert", "event": {"id": 42, "ts": "…", "device_id": 1, "category": "anomaly", "event_type": "fall",
  "severity": "critical", "track_id": 7, "person_id": null, "confidence": 0.8, "lat": …, "lon": …,
  "data": {}, "rule": null, "recording_id": 12}}
{"type": "event", "event": {…same shape, not an alert…}}
```

Dashboard → server:

```jsonc
{"type": "subscribe", "device_ids": [1]}            // null or [] means all devices
{"type": "record", "device_id": 1, "action": "start"}  // or "stop" (operator and above)
```

## 5. Detection logic

### 5.1 Event catalogue

| Category | Types | Source |
|---|---|---|
| `person` | `face_match` | FaceRecognizer, once per track until identified (retried every 5 processed frames) |
| `action` | `running`, `sitting`, `lying`, `falling`, `hands_up`, `punching` | ActionRecognizer |
| `interaction` | `interaction` (close for over 2 s), `approach` (fast closing), `fight` (close + punching or both running) | InteractionDetector |
| `anomaly` | `fall`, `loitering` (over 30 s with little movement), `running`, `crowd` (more than 5 people) | AnomalyDetector |
| `imu` | `fall` (free-fall below 0.5 g, then impact above 2.5 g within 1 s), `running` | IMUAnalyzer on the wearable |
| `geofence` | `breach` (enter or leave a zone) | GPS vs polygons |

Each event key (device, category, type, track, person) has a **20 s cooldown** to avoid floods.

### 5.2 Alerts: "specific person" and "specific action"

An event becomes an **alert** when it matches an enabled **AlertRule** (`kind` + `target` + optional device),
or when it is one of the built-in critical types (fall, fight, face match, geofence breach). Examples:

* *Alert when Ali appears*: `kind=person, target=<Ali's id>, severity=high`
* *Alert on hands up at the gate camera*: `kind=action, target=hands_up, device_id=1`
* *Alert on any loitering*: `kind=anomaly, target=loitering`

Alerts are pushed live (with a browser notification), stored with a snapshot, and by default trigger an
**event clip** (5 s before + 10 s after) that is linked to the alert.

### 5.3 Extension points (if time allows)

* ~~Train an action classifier on keypoint sequences~~: done, see [ACTION_LEARNING.md](ACTION_LEARNING.md).
* **Re-identification** across phones (appearance embeddings) for cross-camera tracking.
* **Sensor fusion**: link the wearer's IMU fall with a camera `fall` within 2 s for higher confidence.

## 6. Database schema

```mermaid
erDiagram
  users ||--o{ events : acknowledges
  devices ||--o{ events : produces
  devices ||--o{ recordings : has
  devices ||--o{ sensor_samples : logs
  persons ||--o{ face_embeddings : has
  persons ||--o{ events : "identified in"
  recordings ||--o{ events : "clip of"
  devices ||--o{ alert_rules : "scoped to"

  users { int id PK; string username UK; string password_hash; string role; bool is_active; datetime created_at }
  devices { int id PK; string name; string token UK; datetime last_seen; float last_lat; float last_lon; datetime created_at }
  persons { int id PK; string name; string category; text notes; datetime created_at }
  face_embeddings { int id PK; int person_id FK; blob embedding "float32[128]"; string image_path }
  alert_rules { int id PK; string name; string kind; string target; int device_id FK; string severity; bool record_clip; bool enabled }
  geofences { int id PK; string name; json polygon; string mode }
  events { int id PK; datetime ts; int device_id FK; string category; string type; string severity; int track_id; int person_id FK; float confidence; float lat; float lon; json data; string snapshot_path; int recording_id FK; bool alert; int acknowledged_by FK; datetime acknowledged_at }
  recordings { int id PK; int device_id FK; datetime started_at; datetime ended_at; string path; string trigger; int frames }
  sensor_samples { int id PK; int device_id FK; datetime ts; float lat; float lon; float accuracy; float acc_mag; float gyro_mag; string motion_state }
```

Files on disk (under `backend/data/`, git-ignored):

```
data/surveillance.db
data/recordings/<device_id>/<YYYYmmdd_HHMMSS>_<manual|event>.mp4
data/snapshots/<device_id>/<timestamp>.jpg
data/faces/<person_id>_<rand>.jpg
```

## 7. Security

* Every dashboard API call and WebSocket requires a JWT. Roles: **viewer** (watch), **operator** (ack, record,
  rules, enrol), **admin** (users, devices, delete recordings).
* Each phone has its own random pairing token; deleting the device revokes it.
* HTTPS everywhere (mkcert). Change `SECRET_KEY` and the default admin password in `backend/.env`.
* Face data is personal data: only enrol people who agreed to it, and keep `data/` out of git (already ignored).

## 8. Seven-day plan (2 to 8 December 2026)

| Day | Date | Goal | Done when |
|---|---|---|---|
| 1 | Wed 2 Dec | Architecture + skeleton (this PR). Python 3.12 venv, `pip install`, mkcert certs. | Backend starts; dashboard login works; simulator streams. |
| 2 | Thu 3 Dec | **Phone streaming on real hardware.** Open the sensor page on 1 to 2 phones, tune fps/quality, check iOS and Android permissions. | Live video, GPS dot on the map and IMU chart from a real phone. |
| 3 | Fri 4 Dec | **Detection + tracking + actions.** Verify YOLO-pose speed (GPU if available), tune action thresholds with real recordings. | Boxes, skeletons and correct action labels for standing, walking, running, sitting and lying. |
| 4 | Sat 5 Dec | **Specific person.** Enrol 3 to 5 people, tune `FACE_MATCH_THRESHOLD`, add a person rule, check alert + clip. | A known face triggers an alert with a clip within 2 s. |
| 5 | Sun 6 Dec | **Interactions + anomalies + IMU.** Tune fight, loitering, crowd and IMU fall (drop the phone on a cushion), plus geofences. | Each event type reproduced on demand and visible in Alerts. |
| 6 | Mon 7 Dec | **Recording, search, polish.** Event search filters, playback, alert acknowledgement, users and roles, error handling. Optional: action classifier, sensor fusion. | Full flow: alert → ack → play clip. |
| 7 | Tue 8 Dec | **Demo + report.** End-to-end test with all phones, record a demo video, write the report and screenshots, freeze the code. | Demo script runs twice without fixes. |

**Risks and mitigations:** if the laptop CPU is too slow, lower `PROCESS_FPS` or the frame width, or use a CUDA GPU.
If HTTPS is a problem on a phone, use an ngrok tunnel. If the campus Wi-Fi blocks device-to-device traffic,
use the laptop's or a phone's hotspot.
