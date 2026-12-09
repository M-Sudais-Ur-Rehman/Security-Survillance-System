# Learned action and interaction recognition

The first version used hand-written keypoint rules. In live tests they confused **sitting with standing**
and **punching with loitering**. Rules cannot get better on their own, so recognition is now done by
learned models that improve from operator feedback, with the rules kept as the version 0 fallback.

```
phone frame ─► YOLO11-pose + ByteTrack ─► per-track 2 s keypoint window ─┬─► action model (per person)
                                                                          └─► interaction model (per close pair)
                     events (with their keypoint window) ─► Alerts page ─► operator: ✓ correct / ✗ it was …
                                                                                   │
           labelled dataset (train / holdout) ◄── recording tool, dataset importer ◄┘
                     │
                     ▼
   retrain (button / every N labels / timer) ─► score on holdout ─► promote only if better ─► hot-swap live
                                                                   └─► otherwise keep as an inactive version
```

## What it recognises

| Task | Labels | Unit |
|---|---|---|
| `action` | 32 classes: posture and movement, falling / staggering / medical distress, gestures, punching / kicking / throwing / weapon handling, bag handling, phone use, smoking, ... | one person |
| `interaction` | 20 classes: approaching, following, talking, handshake, hug, helping, giving object, pushing, fighting, hit with object, knife / gun threat, pickpocketing, snatching, ... | two people within 2 body heights |

The full list, with default alert severities, is in `backend/app/ml/learning/taxonomy.py`; how each class is
trained from public datasets, and the 90 % accuracy gate, is in [DATASETS.md](DATASETS.md).
`ACTION_LABELS` / `INTERACTION_LABELS` in `.env` can restrict the list.

Scene rules stay on top of the learned labels: fall (`falling`, or `lying` right after being upright), loitering
(now only for idle people, so a person punching in place is no longer "loitering"), running, crowd, approach,
geofence. IMU falls from the wearable still come from `ml/imu.py`.

## Models

Both work on a **2-second window** of COCO-17 keypoints, resampled to 32 time steps on a fixed time axis,
so a 2 fps laptop and a 30 fps GPU produce the same input. Keypoints are centred on the hips and scaled by
torso length, which makes them independent of camera distance.

* **ST-GCN** (`ml/learning/stgcn.py`): spatial-temporal graph convolution network on the skeleton graph,
  the standard model for skeleton action recognition. For interactions, both people form one 34-joint graph
  with extra edges between heads, hands and torsos, so the model can learn contact (handshake, hug, push,
  hit). Inputs: position, visibility and velocity per joint. Training uses mirror, scale, rotation, noise
  and joint-dropout augmentation. "base" width (~1.2M parameters) on a GPU, "small" on CPU.
* **Gradient boosting** (`ml/learning/classifiers.py`): ~200 handcrafted window features (pose statistics,
  joint speeds, torso angle, knee/hip geometry, box shape; for pairs: distance, closing speed, hand-to-body
  and foot-to-body distance, overlap). Trains in seconds on a CPU and is strong with little data.

Every retrain trains **both** and keeps whichever scores higher on the holdout set. Early on, with a few
hundred samples, gradient boosting usually wins; once public datasets and weeks of feedback are in, the ST-GCN
usually takes over. Live predictions are smoothed over time per track, so labels do not flicker.

## The learning loop

1. **Collect.** Every action, interaction and anomaly event stores the keypoint window that produced it.
2. **Review.** In **Alerts & Events**, tick *needs review*, open an event and either click *Correct* or pick
   the right label. Each answer becomes a training sample (`confirmed` / `corrected`). Changing your mind
   relabels the same sample.
3. **Retrain.** Retraining runs when you press *Retrain now* on **Model training**, automatically after
   `ACTION_AUTO_RETRAIN_AFTER` new human labels (default 25), or every `ACTION_RETRAIN_HOURS` hours if there
   is new data. It runs in a background thread and never blocks live detection.
4. **Promotion gate.** About 1 in 5 *groups* (a recording session, a reviewed event, an imported video) is put
   in a permanent holdout set when it is first seen, so clips never leak between train and test. The new
   model and the live model are scored on the same holdout set (macro-F1, so rare classes like falling
   count as much as common ones). The new model goes live only if it wins by `ACTION_MIN_IMPROVEMENT` and
   the holdout set has at least 10 samples and its holdout accuracy reaches `ACTION_MIN_ACCURACY` (90 %). Otherwise it is saved as an inactive version you can still
   activate by hand.
5. **Versioning and rollback.** Every version is kept in `backend/models/actions/<task>/v<N>/` with its metrics,
   per-class F1, most frequent confusions, training data counts and decision. *Activate* on any row, or `v0`
   for the original rules, switches the live model within ~2 seconds without a restart. Every switch is
   logged with who made it and why.

**Why not fully automatic self-training?** If a model trains on its own live predictions, its mistakes
become training data and it drifts (it would teach itself that sitting is standing). So human labels drive
learning. Pseudo-labels are optional (`ACTION_PSEUDO_LABEL_CONF=0.95`): only very confident predictions,
rate-limited, weighted 0.3, never used for testing, and capped at half the number of human labels.

## Stability and false-alarm control

Learned or not, live labels pass through the same guards before they become events:

* **Hysteresis** (`ACTION_HOLD_FRAMES=2`): a new label must win 2 analysed frames in a row before it is shown,
  so one-frame flips (standing → sitting → standing) don't turn into events. `falling` switches at once.
* **Pose quality gate**: no action event from a skeleton with fewer than 7 visible joints or no hips (people
  cut off by the frame edge or a desk).
* **Confidence gate** (`ACTION_EVENT_MIN_CONF=0.5`) for learned-model events.
* **Falls the pose model loses**: pose models often drop a person once they are on the floor. The anomaly
  rules raise `fall` when a person who was dropping fast vanishes inside the frame (`lost_after_drop`), or
  when a new track appears lying where an upright person just vanished (`reappeared_lying`). Larger pose
  models with `POSE_CONF=0.3` keep lying people tracked much better (see the benchmark below).

## Real-video benchmark

`scripts/benchmark_clips.py` runs the live pipeline (pose, tracker, recognizers, anomaly rules, event gates)
over public clips listed in `backend/benchmarks/clips.json`. Some clips have hand-labelled segments. Others
are "negative" clips (crowded store, warehouse, hallways, classroom) where nobody falls or fights, so every
alarm there is a false alarm.

```powershell
python scripts\benchmark_clips.py --download
python scripts\benchmark_clips.py --version 0          # rules
python scripts\benchmark_clips.py                      # live model
```

It reports per-label accuracy and confusions, flicker (label changes per tracked person per minute),
false alarms per minute, and fall recall. Run it before activating a model trained on new data.
Results on 6 clips (yolo11s-pose ONNX, CPU, 6 fps, rules v0):

| | before | after this round |
|---|---|---|
| Label flicker | 18.5 changes / person / min | 13.3 |
| False alarms on incident-free clips | 2.1 / min (lying ×6, fall ×2, fight, punching, falling) | **0** |
| Fall in the living-room clip | missed | caught with yolo11m-pose + `POSE_CONF=0.3` (`reappeared_lying`); still missed by yolo11s, which never sees the person on the floor |
| Sitting at a desk (classroom, 728 labelled frames) | 0% (rules say "standing") | rules unchanged; a gradient-boosting model trained on the other people scored 18/18 on a held-out person (rules 0/18) |

## Getting the first model

You need at least 5 training samples for 2+ labels before anything trains. Three ways to get there,
best combined:

### a) Record yourself (best match to your cameras)

**Model training → Record labelled clips**: pick a streaming phone and a label, press *Record*. After a
3 s countdown, the largest person in view (or the two largest people for interactions) is captured as
overlapping 2 s windows, about 2 per second. Record **3 or more sessions of 10–20 s per label**, from
different angles, distances and people. Each session is one group, so some sessions land in holdout. Do
the risky ones (falling, punching, kicking, pushing, fighting) carefully on a mattress, with pads, or acted
slowly.

### b) Public datasets

`scripts/import_videos.py` runs the same pose model over videos and stores windows as `imported` samples.

| Dataset | Gives | Preset | Get it |
|---|---|---|---|
| HMDB51 | sit, stand, walk, run, fall_floor, punch, kick; hug, shake_hands | `hmdb51`, `hmdb51-interaction` | Serre Lab, Brown University (free download, .rar of 51 class folders) |
| UR Fall Detection | falling, lying (per-frame labels) | `urfall` + `--labels-csv` | University of Rzeszów (free; use the cam0 RGB videos/frames and `urfall-cam0-falls.csv`) |
| Le2i Fall | falling, lying (fall start/end per video) | `le2i` | Original site is offline; mirrors exist on Kaggle |
| Hockey Fight | fighting / no_interaction | `hockey` | Bermejo Nievas et al. 2011; mirrors on Kaggle and Academic Torrents |
| RWF-2000 | fighting / no_interaction (CCTV) | `rwf2000` | GitHub mchengny/RWF2000; needs a signed agreement form |
| Your own clips | anything | `folders` (`<root>/<label>/*.mp4`) | |

```powershell
cd backend
python scripts\import_videos.py --preset hmdb51 --root D:\datasets\hmdb51 --dry-run    # check the mapping
python scripts\import_videos.py --preset hmdb51 --root D:\datasets\hmdb51
python scripts\import_videos.py --preset hmdb51-interaction --root D:\datasets\hmdb51
python scripts\import_videos.py --preset urfall --root D:\datasets\urfall --labels-csv D:\datasets\urfall\urfall-cam0-falls.csv
python scripts\import_videos.py --preset rwf2000 --root D:\datasets\RWF-2000
python scripts\train_actions.py --task action
python scripts\train_actions.py --task interaction
```

Notes: HMDB51 "sit" and "stand" are the *movement* of sitting down / standing up, so also record your own
static sitting/standing. NTU RGB+D 60/120 (the largest two-person interaction set) needs an access request
and uses 3D Kinect joints, not the COCO-17 2D joints YOLO-pose gives, so it is not wired in. UCF-Crime only
has video-level anomaly labels, so it does not fit skeleton classifiers.

### c) Review live events

Even with no model, the rule-based events carry windows. Correcting them is training data from day one.

## Hardware profiles

| Machine | Pose model | Settings | Notes |
|---|---|---|---|
| **AMD RX 6600, Windows** (research PC) | `yolo11m-pose.onnx` (or `l`) | `POSE_MODEL=yolo11m-pose.onnx POSE_DEVICE=directml ACTION_DEVICE=directml` | `pip install onnxruntime-directml torch-directml`. ONNX Runtime + DirectML runs the pose model on the GPU. torch-directml trains the ST-GCN on the GPU and falls back to CPU automatically if an op is missing. |
| AMD RX 6600, Linux | `yolo11m-pose.pt` | `POSE_DEVICE=rocm ACTION_DEVICE=rocm`, env `HSA_OVERRIDE_GFX_VERSION=10.3.0` | ROCm build of PyTorch (pytorch.org) |
| NVIDIA | `yolo11m-pose.pt` or `l`/`x` | `POSE_DEVICE=auto` (fp16) | CUDA build of PyTorch |
| CPU laptop | `yolo11n-pose_openvino_model` | `POSE_IMGSZ=480` | `python scripts\export_pose.py --model yolo11n-pose.pt --format openvino --imgsz 480` (Intel CPUs) |

Export and benchmark: `python scripts\export_pose.py --model yolo11m-pose.pt --format onnx --imgsz 640 --device directml`.
It prints the fps of the PyTorch model and of the exported model, plus the `.env` lines to use.
`GET /api/health` shows which backend and device the pose model is really using.

## API (all under `/api`, operator role for writes)

| Method | Path | |
|---|---|---|
| GET | `/actions/labels` | `{action: [...], interaction: [...]}` |
| POST | `/events/{id}/feedback` | `{correct, label?}` → updated event; `data.feedback` holds the review |
| GET | `/events?reviewable=true` | events with a window and no review yet |
| GET | `/actions/{task}/dataset` | counts per label and source, holdout counts |
| GET | `/actions/{task}/models` | `{active, versions[], history[]}` |
| POST | `/actions/{task}/models/{version}/activate` | switch / roll back (0 = rules) |
| POST | `/actions/{task}/retrain` | start a background training run |
| GET | `/actions/{task}/training` | `{state, step, last_result, new_labels, auto_retrain_after}` |
| POST | `/actions/record` | `{device_id, task, label, seconds, delay}` start a labelled recording |

The dashboard WebSocket `frame` message also carries `labeling` (recording progress), `models` (live
versions) and each detection's `action_conf`.

## Files

```
backend/app/ml/learning/windows.py      window format, resampling, normalisation, features
backend/app/ml/learning/stgcn.py        ST-GCN (1-person and 2-person graphs)
backend/app/ml/learning/classifiers.py  gradient boosting, rules baseline
backend/app/ml/learning/dataset.py      samples, group-based holdout split
backend/app/ml/learning/registry.py     versions, active pointer, history, hot reload
backend/app/ml/learning/trainer.py      retrain + promotion gate + auto-retrain loop
backend/app/ml/learning/live.py         per-frame recognizers, pseudo-labels
backend/app/ml/learning/devices.py      CUDA / ROCm / DirectML / CPU selection
backend/app/ml/pose_onnx.py             ONNX Runtime pose + ByteTrack (DirectML path)
backend/app/api/actions.py              REST API above
backend/scripts/export_pose.py | import_videos.py | train_actions.py
dashboard/src/pages/TrainingPage.tsx, dashboard/src/components/FeedbackBox.tsx
```

Data lives in `backend/data/action_dataset/` (samples), `backend/data/action_windows/` (event windows) and
`backend/models/actions/` (model versions). Back these up with the database.
