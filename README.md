# Security Surveillance System

Multi-sensor surveillance with a web command center. Phones act as sensor nodes, streaming **camera**,
**GPS** and **gyroscope/accelerometer** data to a laptop server. The server detects people, their actions,
interactions and anomalies, recognises enrolled faces, records footage and raises alerts.

* **Login and roles**: admin, operator and viewer accounts
* **Live dashboard**: video from every phone with boxes, skeletons, track IDs, actions and names
* **Live map**: phone positions, GPS trails, geofences and alert locations
* **Wearable IMU**: motion state chart and fall detection
* **Specific person detection**: face recognition against enrolled photos
* **Specific action detection**: standing, walking, running, sitting, lying, falling, hands up, punching, kicking
* **Interactions and anomalies**: talking, handshake, hug, pushing, fighting, approach, loitering, crowd, fall, geofence breach
* **Self-improving recognition**: operators confirm or correct events, models retrain and are promoted only
  when they beat the live model on a held-out test set, with versioning and one-click rollback
  ([docs/ACTION_LEARNING.md](docs/ACTION_LEARNING.md))
* **Alert case management**: a shared alert queue where operators acknowledge, assign, escalate (re-notifies),
  add notes and resolve alerts with a disposition (real incident, false alarm, test, duplicate). Every step is on the
  case timeline and in the printable incident report; reports show time to resolve and the false-alarm rate
* **Live wall tools**: digital zoom and pan, camera tour, alarm flash on the camera that raised an alert, record all, stream restart
* **Recording and storage**: manual recordings and automatic event clips (5 s before, 10 s after), snapshots, searchable event history

The full design is in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

```
backend/          FastAPI server, ML pipeline, DB, recordings
  app/api/        REST endpoints (auth, devices, events, rules, geofences, recordings, persons)
  app/ws/         WebSockets: /ws/sensor (phones) and /ws/dashboard (command center)
  app/ml/         pose_tracker (+ pose_onnx), actions (rules), face, interaction, anomaly, imu, geofence
  app/ml/learning/ learned action/interaction models, dataset, registry, trainer
  app/services/   pipeline (per phone), events/alerts, recorder, dashboard hub
  scripts/        download_models.py, make_certs.ps1, simulate_phone.py,
                  export_pose.py, import_videos.py, train_actions.py
  tests/          pytest suite (python -m pytest tests)
dashboard/        React + Vite + TypeScript command center
sensor-client/    Web page the phones open (served by the backend at /sensor/)
docs/             Architecture, API and message formats, DB schema, 7-day plan
```

## Requirements

* Windows 10/11 laptop with **Python 3.12** (not 3.13 or 3.14: some ML wheels lag behind) and **Node.js 20+**
* [mkcert](https://github.com/FiloSottile/mkcert) for HTTPS: `winget install FiloSottile.mkcert`
* Phones and laptop on the **same Wi-Fi** (or the laptop on a phone hotspot)
* Optional GPU: AMD/Intel on Windows via DirectML, NVIDIA via CUDA, AMD on Linux via ROCm
  (see [docs/ACTION_LEARNING.md](docs/ACTION_LEARNING.md#hardware-profiles))

## Quick start (one click, Windows)

Double-click **`start.bat`** in the repo folder. The first run creates the Python environment, installs packages,
downloads models and builds the dashboard (10 to 20 minutes); later runs start in seconds. It then opens
**http://localhost:8000** (or https if `certs/` exists or mkcert is installed). Log in with `admin` / `admin123`.
After a `git pull`, run `start.bat -Rebuild` to rebuild the dashboard. `start.bat -NoML` starts without the models.

## 1. Backend setup (PowerShell)

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then edit SECRET_KEY and ADMIN_PASSWORD
python scripts\download_models.py
```

For GPU, install the CUDA build of PyTorch first, following https://pytorch.org/get-started/locally/

## 2. HTTPS certificate (phones need it for camera, GPS and motion)

```powershell
powershell -ExecutionPolicy Bypass -File backend\scripts\make_certs.ps1
```

This writes `certs/cert.pem` and `certs/key.pem` for your LAN IP and prints the phone URL.
On each phone, either install mkcert's `rootCA.pem` (shown by the script), or open the page once and accept the
certificate warning.

Alternative: run the backend without TLS and use `ngrok http 8000`, then open the ngrok https URL on the phone.

## 3. Run the backend

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile ..\certs\key.pem --ssl-certfile ..\certs\cert.pem
```

* On first start an admin user is created from `.env` (default `admin` / `admin123`; change it).
* Check `https://localhost:8000/api/health`: it shows whether YOLO and the face models are loaded.
* API docs are at `https://localhost:8000/docs`.
* Allow Python through the Windows firewall on private networks when asked.

## 4. Run the dashboard

```powershell
cd dashboard
npm install
npm run dev
```

Open http://localhost:5173 and log in. The dev server proxies `/api` and `/ws` to `https://localhost:8000`.

For a single-port demo, run `npm run build`; the backend then serves the dashboard at `https://<laptop-ip>:8000/`.

## 5. Connect cameras

**Phone:**
1. Dashboard → **Devices** → name it, type *Phone* → **Add**. The link and the **QR** code already
   use the laptop's LAN address, even when the dashboard is open on localhost.
2. Scan the QR code with the phone, or open the link.
3. Choose the camera, resolution and rotation, tap **Start streaming**, and allow camera, location and
   motion access. The page keeps the screen awake, reconnects by itself and adapts quality to the Wi-Fi.

**USB webcam, RTSP/IP camera, HTTP stream or video file:**
1. Dashboard → **Devices** → pick the type and enter the source (`0`, `rtsp://user:pass@ip/...`, `http://...`, `C:/clip.mp4`).
2. Click **Test**, then **Add**. The server opens the camera and reconnects automatically if it drops.

No camera handy? Simulate one or more phones with a webcam, a video file or a test pattern:

```powershell
python backend\scripts\simulate_phone.py --token <device token> --source 0 --insecure
python backend\scripts\camera_check.py --insecure      # live health of every camera
```

See [docs/CAMERA.md](docs/CAMERA.md) for the streaming protocol, health metrics and tuning for CPU, AMD and NVIDIA.

## 6. Use it

* **Persons**: enrol a person with 3 to 5 clear face photos.
* **Rules & Zones**: alert on a specific person, action, anomaly or interaction, and draw geofences
  (`lat,lon; lat,lon; …`). Falls, fights, face matches and geofence breaches alert by default.
* **Alerts & Events**: filter and search history, view snapshots, play the linked clip, acknowledge alerts.
* **Recordings**: manual recordings (Record button on a live tile) and event clips.
* **Users** (admin): add operators and viewers.
* **Model training**: record labelled clips from a phone, see the training data per label, retrain, compare
  model versions and roll back. In **Alerts & Events**, tick *needs review* and confirm or correct events;
  every answer becomes training data.

## Configuration (`backend/.env`)

| Variable | Default | Meaning |
|---|---|---|
| `SECRET_KEY` | `dev-secret-change-me` | JWT signing key |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | `admin` / `admin123` | First admin account |
| `DATABASE_URL` | `sqlite:///./data/surveillance.db` | Any SQLAlchemy URL (Postgres works) |
| `ML_ENABLED` | `true` | Turn off to test the web stack without ML |
| `POSE_MODEL` | `yolo11n-pose.pt` | n/s/m/l/x size; `.pt`, OpenVINO folder, or `.onnx` (see `scripts/export_pose.py`) |
| `INFERENCE_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `dml` (DirectML: AMD/Intel GPU on Windows). Used by the pose and face models |
| `POSE_DEVICE` | *(empty)* | Overrides `INFERENCE_DEVICE` for the pose model only: `auto`, `cuda`, `rocm`, `directml`, `cpu` |
| `POSE_RUNTIME` | `auto` | `auto` (OpenVINO on CPU, ONNX + DirectML on AMD, PyTorch on CUDA), `torch`, `openvino`, `onnx`, `dml`, `onnx-native` (own ONNX decoder + ByteTrack) |
| `POSE_CONF` | `0.25` | Person confidence; low-score boxes feed the tracker and keep people lying on the floor tracked (action events have their own gate, `ACTION_EVENT_MIN_CONF`) |
| `POSE_IMGSZ` | `640` | Inference size; must match the export size for ONNX/OpenVINO |
| `ACTION_DEVICE` | `auto` | Where the ST-GCN trains and runs: `auto`, `cuda`, `rocm`, `directml`, `cpu` |
| `ACTION_AUTO_RETRAIN_AFTER` | `25` | Retrain after this many new human labels (0 = off) |
| `ACTION_MIN_IMPROVEMENT` | `0.01` | Holdout macro-F1 gain a new model needs before it goes live |
| `PROCESS_FPS` | `10` | Max frames analysed per second per camera |
| `FACE_MATCH_THRESHOLD` | `0.363` | SFace cosine similarity; raise it to reduce false matches |

## Troubleshooting

* **Phone shows no camera or sensors**: the page must be opened over `https://`. Plain http only works on localhost.
* **iPhone has no IMU data**: tap Start again; iOS asks for motion permission only after a button tap.
* **Phone can't reach the laptop**: check the firewall (port 8000, private network) and that both are on the same network.
  Some campus networks block device-to-device traffic, so use a hotspot.
* **Slow or laggy detection**: lower `PROCESS_FPS`, keep `yolo11n-pose`, or use a GPU.
