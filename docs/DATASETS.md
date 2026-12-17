# Activity classes and training datasets

This is the plan for growing recognition from 9 camera actions, 6 interactions and 9 wearable activities to
**32 camera actions, 20 two-person interactions and 12 wearable activities**, trained on public datasets,
with a hard **90 % held-out accuracy gate** before any model goes live.

## 1. Class taxonomy

The single source of truth is `backend/app/ml/learning/taxonomy.py`. Training, importing, the labels you can
record or correct with, and the default alert severities all read from it.

**Camera, one person (`action`)**

| Group | Classes | Default alert |
|---|---|---|
| Posture / movement | standing, walking, running, sitting, lying, sitting_down, standing_up, squatting, picking_up, jumping, climbing, exercising | climbing: medium |
| Safety / health | falling, staggering, medical_distress (holding head/chest/back/neck, vomiting), coughing_sneezing | falling: critical, medical_distress: high, staggering: medium |
| Gestures | hands_up, waving, pointing, clapping | |
| Aggression / suspicious | punching, kicking, throwing, weapon_handling, dropping_object, reaching_into_pocket, bag_handling, carrying_heavy | weapon_handling: critical, throwing: medium, dropping_object: low |
| Everyday | using_phone, eating_drinking, smoking, other | smoking: low |

**Camera, two people (`interaction`)**

| Group | Classes | Default alert |
|---|---|---|
| Movement | no_interaction, approaching, walking_apart, following | following: low |
| Social | talking, handshake, hug, high_five, pat_on_back, helping (supporting someone) | helping: medium |
| Exchange | giving_object, carrying_together | |
| Conflict | pointing_at, pushing, fighting, hit_with_object, knife_threat, gun_threat | knife/gun/hit_with_object: critical, fighting: high, pushing: medium |
| Theft | pickpocketing, snatching | high |

The old labels (punching, hands_up, ...) keep their old alert behaviour, because the rule-based v0 also
produces them and those guesses caused false alarms before. "other" is the harmless catch-all and is never
stored as an event. Every non-quiet class is still logged as a searchable event; only classes with a
severity raise an alert by default (change it per camera in Alert rules).

**Wearable (`imu`)**: standing, sitting, lying, walking, running, upstairs, downstairs, jumping, fall, and new:
**cycling, picking_up, getting_up** (getting_up after a fall is the "recovered" signal).

Not in this round, on purpose: abandoned object / loitering / crowd stay rule-based (they are scene rules,
not poses), and UCF-Crime style "robbery / arson / vandalism" need a video model, not a skeleton model
(see section 5).

## 2. Datasets

### Camera (skeleton)

All skeleton data uses the COCO-17 joint layout that our YOLO-pose model outputs, so windows look like the
live ones. The PYSKL / MMAction2 2-D pickles were extracted with HRNet, a stronger pose model than ours.

| Dataset | Gives us | Size | Licence / access | Login? |
|---|---|---|---|---|
| **NTU RGB+D 120** (2-D skeletons, `ntu120_2d.pkl`) | 26 two-person interactions incl. punch, kick, push, knife, gun, grab stuff, touch pocket; falling, staggering, pain, phone, bag, throw, ... | 114,480 clips, 106 people | Non-commercial research only. Release agreement via ROSE Lab | **Yes: request form, institutional email + supervisor** |
| NTU RGB+D 60 | subset of NTU120 | 56,880 clips, 40 people | same | same login |
| HMDB51 (2-D, `hmdb51_2d.pkl`) | smoke, climb, shoot_gun, draw_sword, punch, kick, fall_floor, hug, shake_hands, push, hit | 6,766 clips | CC BY 4.0; skeletons from OpenMMLab | No |
| UCF101 (2-D, `ucf101_2d.pkl`) | punch / boxing, climbing, exercise | 13,320 clips | free for research | No |
| Kinetics-400 skeletons | smoking, texting, climbing ladder, faceplanting, slapping, wrestling, headbutting, high five | ~260k clips | CC BY 4.0 annotations; hosted on OpenXLab | **Yes: free OpenXLab account** |
| UR Fall Detection | falling / lying, per-frame labels | 30 falls + 40 daily-life sequences | free for research | No |
| Le2i Fall | falling / lying | ~190 videos | original site offline; Kaggle mirror | **Yes: Kaggle account** |
| RWF-2000 | real CCTV fights vs non-fights | 2,000 clips | non-commercial; signed agreement | **Yes: agreement form** |
| Hockey Fight | fighting / no fighting | 1,000 clips | research; Kaggle / Academic Torrents | Kaggle account (or torrent) |
| UCF-Crime | 13 crime types, video-level labels | 1,900 videos, 128 h, ~100 GB | research; Dropbox links on the CRCV page | No (but no skeleton labels; see section 5) |
| **CHAD** (Charlotte Anomaly Dataset, `CHAD_Meta`) | real parking-lot CCTV (4 cameras): people walking, standing, loitering as "normal" negatives; per-person boxes, keypoints and re-ID ids; frame-level anomaly flags only | 412 videos, 1.15 M frames | research; commercial use: invent@charlotte.edu. Google Drive links on github.com/TeCSAR-UNCC/CHAD | No |

Domain matters more than size (lesson of 2026-12-17): a model trained on Kinect / lab skeletons plus falls that
were the only clips extracted with YOLO learned "YOLO-looking skeleton = fall" and called 96 % of live people
falling, while scoring 91.6 % on NTU holdout. So every round now also needs everyday clips from real cameras:
CHAD (`build_cache --dataset chad --root .../CHAD_Meta`, normal windows labelled by the rules where they agree for
90 % of the window, else "other"), Le2i including its pre-fall frames (`import_videos.py --preset le2i`), and the
operator's own labelled clips. A model is promoted only if it also beats the rules on a replayed live capture.

### Wearable (IMU)

| Dataset | Gives us | Size | Licence / access | Login? |
|---|---|---|---|---|
| UCI-HAR | walk, stairs, sit, stand, lie (waist phone) | 30 people | CC BY 4.0 | No |
| WISDM v1.1 | walk, jog, stairs, sit, stand (pocket phone) | 36 people | research | No |
| **WISDM 2019** (new loader) | walk, jog, sit, stand, phone acc+gyro | 51 people | CC BY 4.0 | No |
| **PAMAP2** (new loader) | **cycling**, walk, run, stairs, rope jumping, lie, sit, stand | 9 people, 100 Hz | CC BY 4.0 | No |
| KU-HAR | 18 classes; now also **pick up** and **lie-to-stand** | 90 people | CC BY 4.0 (Mendeley) | No |
| **UP-Fall** (new loader) | 5 fall types, pick up, jump, walk, sit, lie (belt IMU + 2 cameras) | 17 people | research; Google Drive after a form | **Yes: form** |
| MobiAct v2 | 4 fall types + daily activities (pocket phone) | 66 people | non-commercial; signed agreement by email | **Yes: email bmi@hmu.gr** |
| SisFall | 15 fall types + 19 daily activities (waist) | 38 people | research; original site offline | Mirror / ask authors |

Licences: NTU, RWF-2000 and MobiAct forbid commercial use without permission. They are fine for the final
year project; a commercial release would need permission from those labs or retraining on CC BY data plus
your own recordings.

## 3. Training and the 90 % gate

```
download (PC) ─► build_cache (skeleton windows, same format as live) ─► train ST-GCN ─► test split ─► ≥ 90 %? ─► register ─► activate
```

* **Held-out = people or videos the model never saw**: NTU cross-subject split, HMDB/UCF split 1, K400 val,
  wearable datasets 20 % of subjects. Model selection and early stopping use a validation set carved out
  of the training people; the test split is scored once at the end.
* **Gate**: `training.actions.train` registers a model only if test accuracy ≥ `--min-accuracy` (0.90), and makes
  it live only with `--activate`. `training.imu.train_har` installs the wearable model only above 0.90;
  otherwise it stays in `models/har/rejected/` (exit code 2). The in-app retrain loop now also refuses to
  promote below `ACTION_MIN_ACCURACY=0.90`.
* **If a model lands under 90 %**, `--prune-below 0.8` drops the classes whose validation F1 is under 0.8 and
  retrains, trading a few classes for accuracy. The report lists exactly which classes held it back.
* Reports (`report.md`, `metrics.json`) give accuracy, macro-F1, per-class precision / recall / F1, accuracy per
  source dataset and the most frequent confusions.

What to expect, honestly: published 2-D skeleton models reach about 90 to 94 % on NTU60 cross-subject with
full clips. We merge look-alike classes (which helps) but classify 2-second windows (which hurts), so the
interaction model should clear 90 % and the action model is borderline until pruned. HMDB / UCF / Kinetics
skeletons are much noisier (in-the-wild video), so smoking, climbing and weapon handling may not survive the
gate at first. And 90 % on a dataset's test people is not 90 % on your cameras: run
`scripts/benchmark_clips.py` and review live events before trusting a model on site.

## 4. Runbook for the research PC (moderate load)

```powershell
cd D:\SecuritySurveillance\train-main\backend          # its own clone + venv, never live-main or D:\csi
$env:YOLO_AUTOINSTALL="false"
python scripts\download_datasets.py --root D:\datasets --list
python scripts\download_datasets.py --root D:\datasets                     # no-login datasets
python scripts\download_datasets.py --root D:\datasets --only ntu120_2d --accept-ntu-terms   # after NTU approval

# wearable model (small, minutes)
python -m training.imu.train_har --data D:\datasets\har --device dml --pause-ms 5

# camera models
python -m training.actions.build_cache --dataset hmdb51 --pkl D:\datasets\skeleton\hmdb51_2d.pkl
python -m training.actions.build_cache --dataset ucf101 --pkl D:\datasets\skeleton\ucf101_2d.pkl
python -m training.actions.build_cache --dataset ntu120 --pkl D:\datasets\skeleton\ntu120_2d.pkl
python -m training.actions.build_cache --dataset local
python -m training.actions.train --task interaction --device directml --batch 64 --pause-ms 10
python -m training.actions.train --task action      --device directml --batch 64 --pause-ms 10 --prune-below 0.8
python -m training.actions.train --task action --resume ...                # after a crash: continues from the last epoch
```

Checkpoints are written after every epoch (`data/action_training/<task>/last_r*.pt`). Keep `--batch 64`
and `--pause-ms 10` or more on the RX 6600; raise them only if temperatures stay low. NTU120 caching needs
about 16 GB of RAM; build NTU60 instead if the PC has less.

## 5. Not covered by skeleton models

UCF-Crime, XD-Violence and similar sets label whole videos (robbery, arson, explosion, vandalism, road
accident). A skeleton window cannot see fire, a car crash or a broken window. That needs a video-clip
model (e.g. a pre-trained video transformer features + weakly supervised anomaly head), which is a
separate, heavier project. Road accidents and arson are better served by an object / scene detector.
