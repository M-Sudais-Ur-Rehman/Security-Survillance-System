# GPS, wearable IMU and camera fusion

This document covers the two non-camera sensors (GPS and the wearable accelerometer/gyroscope) and
how they are fused with the cameras. It complements [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Sensor nodes and roles

Every node connects to `wss://<server>:8000/ws/sensor?token=<device token>` and declares a role in
its `hello` message. The role is stored on the device and can also be set from the dashboard
(`PATCH /api/sensors/devices/{id}`).

| Role | Typical hardware | What the server runs |
|------|------------------|----------------------|
| `camera` | phone on a tripod / wall | person detection, pose, actions, faces; GPS gives the camera's position; IMU only for **tamper detection** (`camera_moved`) |
| `wearable` | phone in a pocket or on a belt, or the [ESP32 wearable](../firmware/esp32_wearable) | activity recognition, falls, steps, SOS, GPS zones / routes / loitering |
| `both` | body-worn phone (body cam) | everything above; the camera never links to its own wearer |

A device can be assigned a **wearer** (`person_id`, an enrolled person) and a **patrol route**.

## 2. Wearable IMU pipeline (`app/ml/imu.py`)

```mermaid
flowchart LR
  S["IMU batches<br/>~60 Hz, m/s², deg/s"] --> U["unit check<br/>g vs m/s²"]
  U --> R["resample to 50 Hz<br/>(gap-aware)"]
  R --> W["2.56 s window<br/>every 0.5 s"]
  W --> H["HAR: ONNX TCN<br/>or heuristic"]
  H --> T["smoothing +<br/>hysteresis"]
  R --> F["fall detector<br/>free fall → impact → posture"]
  R --> C["step counter"]
  F --> P["post-fall monitor<br/>I'm OK / no recovery"]
  R --> M["motion energy 2 Hz<br/>→ fusion"]
```

* **Canonical signal** (`app/ml/imu_signal.py`): acceleration including gravity in g, gyro in rad/s,
  50 Hz, 128-sample windows, 8 channels `ax ay az gx gy gz |a| |g|`. The same code prepares the
  training data, so the model sees identical inputs live and offline.
* **Activity labels**: `standing, sitting, lying, walking, running, upstairs, downstairs, jumping, fall`.
* **Learned model** (`models/har/har_tcn.onnx`): a residual dilated temporal CNN trained by
  `training/imu/train_har.py` on UCI-HAR, WISDM, KU-HAR, SisFall, MobiAct and our own recordings,
  with random 3-D rotation augmentation so it does not depend on how the phone sits in the pocket.
  It runs on CPU in well under a millisecond per window (GPU launch overhead is not worth it).
* **Heuristic fallback** (used until a model is trained): motion energy and step cadence give
  still / walking / running / jumping; posture comes from the angle between gravity and an
  "upright" reference learnt automatically while the person walks. A pocket sensor cannot tell
  sitting from lying on the back (the thigh is horizontal in both), so lying is reported when
  the thigh is rolled onto its side or inverted. The learned model plus the camera fill that gap.
* **Fall detector** (`app/ml/fall.py`), decided 2.5 s after the impact:
  1. optional free fall (|a| < 0.6 g for ≥ 60 ms)
  2. impact |a| > 2.3 g after free fall, or > 3.0 g without
  3. posture change ≥ 40° between before and after, or lying still afterwards
  4. confidence from peak g, free fall, rotation speed, stillness and the model's p(fall)

  Rejected on purpose: jumps and stamping (no posture change, still moving), sitting down hard
  (< 3 g, no free fall), and **a dropped phone**, recognised by true free fall (< 0.12 g, a falling
  body never gets that low) followed by perfect stillness (no breathing or micro-motion). That one
  is reported as `imu/device_dropped` instead of a fall.
* **After a fall** the wearer's phone vibrates and shows **"I'm OK"** for `FALL_CHECK_SECONDS`
  (30 s). Pressing it logs `fall_cancelled`. With no answer and no recovery (walking again, or
  standing for 5 s) the server raises `fall_no_recovery` (critical) after 30 s.
* **Stream loss**: browsers pause motion sensors when the page is in the background or the screen
  locks. The phone reports `visibility` changes, re-acquires the screen wake lock when it returns,
  and shows a banner. If a connected wearable sends no motion data for 15 s the server raises
  `imu/wearable_signal_lost` (medium) with the reason, so operators know falls are not covered.
* **Permissions**: the iOS motion permission is requested from the Start tap; denied permissions,
  non-HTTPS pages and silent sensors (no events in 3 s) are shown to the wearer with how to fix
  them and reported to the dashboard as `sensor_error`.
* **SOS**: hold the red button for 1.5 s on the phone (or the ESP32 button) → `imu/sos`, critical,
  never de-duplicated.

## 3. GPS pipeline (`app/ml/gps.py`)

* **Kalman filter**: constant-velocity model in a local metric frame; measurement noise from the
  reported accuracy; 99.9 % Mahalanobis gate rejects jumps; three consistent rejected fixes in a
  row re-initialise the filter (a real relocation, e.g. after a tunnel). Speed blends the filter
  velocity with the chip's Doppler speed. The dashboard gets both filtered and raw positions.
* **Network vs GPS fixes**: phones first report Wi-Fi / mobile-network positions (often a few
  hundred metres off, sometimes with an optimistic accuracy) and only later a real GPS lock.
  Fixes worse than `GPS_MAX_ACCURACY_M` (75 m) are ignored for 30 s after any good fix. Rejected
  fixes that agree with each other (within 15 s) re-initialise the filter when their accuracy is
  at least twice as good as the fixes the estimate was built from, even while the wearer is still
  (a phone on a desk or a camera phone used to stay locked on its first Wi-Fi position), when the
  device is moving and the fixes are of similar quality, or when nothing has been accepted for 30 s.
  The phone page warns when it only gets approximate (> 100 m) fixes: Precise location / Google
  Location Accuracy is off, the phone is indoors, or it is a laptop (no GPS chip).
* **Zones** (`/api/geofences`): polygon or circle (`center` + `radius_m`), `mode` inside / outside /
  both, optional `dwell_seconds`. Transitions need two consecutive fixes outside a hysteresis band
  of half the GPS error, so a person standing on the boundary does not flap. Events: `enter`,
  `exit`, `dwell`, and the old `breach` for alerting transitions (existing rules keep working).
* **Loitering**: staying within 25 m (+ GPS error) for 5 minutes. The anchor follows slow drift.
* **Routes** (`/api/routes`): a polyline with a corridor width; `route_deviation` when the wearer
  leaves it and `route_rejoined` when back.
* **Speeding** (`GPS_SPEED_LIMIT_MPS`, off by default) and **GPS lost** (no fix for 60 s while online).
* **Indoor drift suppression**: indoors GPS wanders by tens of metres around a seated person. When
  the wearable reports a static posture with near-zero motion energy (and always for fixed camera
  nodes), the filter applies a zero-velocity update and down-weights fixes, so the dot stays put and
  no false zone exits, route deviations or odometer metres are produced. A clear Doppler speed above
  2 m/s overrides the hint (a seated passenger in a moving vehicle).

## 4. Camera ⇄ wearable fusion (`app/services/fusion.py`)

**Linking** a wearable to a camera track, strongest first:

| Method | How | Score |
|--------|-----|-------|
| manual | operator picks the track in the dashboard | 1.0 |
| face | the device's wearer (`person_id`) is recognised on the track | 0.95 |
| motion | the wearer's motion energy correlates (Pearson r ≥ 0.6, margin ≥ 0.15 over the next track, 3 checks in a row) with the track's speed over 20 s, on a camera within 80 m (GPS) | r |

Robustness rules: motion matching searches ±1 s of time shift (residual clock offset, camera
latency); a motion link only switches to another track that correlates at least 0.1 better; a track
can carry only one wearer (the stronger claim wins, manual > face > motion); and when the tracker
re-numbers a person after an occlusion, a new track starting within 0.6 body heights of where the
linked one vanished (within 3 s) inherits the link. Links expire 10 s after the track disappears. Linked tracks carry `wearable_id` / `wearer_name` in
the frame detections so the dashboard can label them.

**Cross-confirmation**:

* IMU fall + camera fall on the linked (or a nearby unlinked) track within 6 s → `fusion/fall_confirmed`,
  critical, confidence `1 - (1 - p_imu)(1 - p_cam)`.
* camera fall on a linked track while the wearable felt no impact and the wearer kept moving →
  `fusion/fall_disputed` (informational, likely a camera false alarm).
* IMU running + camera running on the linked track → `fusion/running_confirmed`.

Device clocks are mapped to server time from message arrival times, so phones and ESP32 boards
without NTP still line up with the cameras.

## 5. Protocol additions

Phone → server (text frames): existing `hello`, `gps`, `imu`, `ping`, plus

```json
{"type": "hello", "role": "wearable", "kind": "phone", "acc_unit": "m/s2", "gyro_unit": "deg/s"}
{"type": "sos", "source": "button"}
{"type": "fall_ok", "event_id": 42}
{"type": "label", "label": "walking"}        // start recording training data; {"label": null} stops
{"type": "battery", "level": 0.82, "charging": false}
{"type": "visibility", "state": "hidden"}     // page backgrounded / screen locked ("visible" on return)
{"type": "sensor_error", "sensor": "imu", "error": "motion permission denied"}
```

Server → phone: `fall_check {event_id, seconds}`, `activity {activity, conf, steps, posture}` (1 Hz),
`label_ack {ok, recording | saved, seconds}`.

Server → dashboard (all fields additive):

```json
{"type": "gps", "device_id": 3, "lat": 33.68441, "lon": 73.04791, "raw_lat": 33.68443, "raw_lon": 73.04788,
 "accuracy": 6.0, "speed": 1.38, "heading": 92.0, "altitude": null, "t": 1764690000000, "moving": true,
 "zones": [2], "route_offset_m": 4.2}
{"type": "imu", "device_id": 3, "acc": 10.2, "gyro": 35.0, "state": "walking", "activity": "walking",
 "activity_conf": 0.91, "probs": {"walking": 0.91, "...": 0.0}, "posture": "upright", "steps": 412,
 "cadence_spm": 112.0, "battery": 0.8, "model": "heuristic", "role": "wearable", "recording_label": null,
 "ax": 0.3, "ay": 9.6, "az": 1.2, "gx": 12.0, "gy": 3.0, "gz": 1.0,
 "linked": {"camera_id": 1, "track_id": 7, "method": "face"}}
{"type": "fusion_link", "wearable_id": 3, "camera_id": 1, "track_id": 7, "person_id": 2, "score": 0.95,
 "method": "face", "linked": true}
{"type": "fall_check", "device_id": 3, "event_id": 42, "deadline_ts": 1764690030.0}
{"type": "fall_check_result", "device_id": 3, "event_id": 42, "ok": true}
{"type": "wearable_status", "device_id": 3, "imu_live": false, "visibility": "hidden",
 "reason": "app in background or screen locked", "errors": {"gps": "permission denied"}}
```

New event types (category / type): `imu` fall, fall_no_recovery, fall_cancelled, device_dropped, sos, wearable_signal_lost;
`anomaly` camera_moved; `geofence` enter, exit, dwell, breach; `gps` loitering, route_deviation,
route_rejoined, speeding, gps_lost; `fusion` fall_confirmed, fall_disputed, running_confirmed.
Alert rules can target these with `kind` = the category and `target` = the type.

## 6. REST API

| Method | Path | Role | Purpose |
|--------|------|------|---------|
| GET | `/api/sensors/state` | viewer | live state of every online node + fusion links |
| GET | `/api/sensors/{id}/state` | viewer | one node |
| PATCH | `/api/sensors/devices/{id}` | operator | `role`, `kind`, `name`, `person_id` (wearer), `route_id` |
| GET | `/api/sensors/{id}/track?since=&until=` | viewer | 1 Hz history: position, speed, heading, activity, steps |
| GET/POST | `/api/sensors/fusion/links` | viewer / operator | current links; manual link `{wearable_id, camera_id, track_id}` (nulls unlink) |
| POST | `/api/sensors/{id}/label` | operator | save a labelled window `{label, start, end}` (epoch s) of a live wearable |
| POST | `/api/sensors/feedback/{event_id}` | operator | `{correct, label?}` verdict on an IMU / fusion event, saved as training data |
| GET / DELETE | `/api/sensors/dataset[/{id}]` | viewer / operator | labelled recordings and per-label totals |
| GET | `/api/sensors/models` | viewer | HAR backend, model metrics, ONNX Runtime providers |
| POST | `/api/sensors/models/reload` | admin | load a newly trained model without restarting |
| GET/POST/PUT/DELETE | `/api/routes[/{id}]` | viewer / operator | patrol routes `{name, polyline, corridor_m}` |
| PUT | `/api/geofences/{id}` | operator | edit a zone (new: circle zones, dwell) |

## 7. Human in the loop → retraining

1. Wearers record labelled activities from the phone page (*Record training data*), and operators
   mark IMU alerts correct / wrong from the dashboard (`/api/sensors/feedback`). Both save
   canonical 50 Hz `.npz` files under `data/imu_dataset/<label>/`.
2. `python -m training.imu.train_har --data <datasets folder containing imu_dataset>` retrains on
   public datasets plus these recordings (or `--finetune models/har/har_tcn.pt` to adapt quickly).
3. `POST /api/sensors/models/reload`. See [training/imu/README.md](../backend/training/imu/README.md).

## 8. Testing without hardware

* `python scripts/simulate_wearable.py --token <token> --insecure` streams a scripted day
  (walking, running, sitting down hard, a fall answered with "I'm OK", ...) with a GPS walk.
* `pytest backend/tests` runs unit tests for GPS (filtering, outliers, zones, loitering, routes),
  IMU (activities, falls vs. look-alikes, dropped phone, recovery, steps, units, gaps), fusion
  (motion / face linking, confirmed and disputed falls, body cams, distance gating) and end-to-end
  WebSocket flows through the real FastAPI app.
