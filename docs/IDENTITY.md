# Person identification and duplicate-ID detection

Every person a camera sees gets one persistent identity, shown as `G12` on the live overlay. The
same person keeps the same ID across cameras, when they leave and come back, and on later days.
Operators can name an identity, enrol it for face recognition, merge duplicates and split wrong
links. The system also looks for identity problems on its own and queues them for review.

Code: `backend/app/ml/reid.py` (live registry), `backend/app/services/identities.py` (database,
background checks), `backend/app/api/identities.py` (REST), `dashboard/src/pages/IdentitiesPage.tsx`.

## How an ID is assigned

1. **Enrolled person**: if face recognition names the person, they get that person's identity.
2. **Face**: an unknown face is averaged over the track (at least 2 good face samples) and compared
   with every identity kept in memory (`IDENTITY_RETENTION_DAYS`, default 30). A link needs
   similarity >= `REID_FACE_THRESHOLD` (0.45) and a margin of 0.08 over the next best identity.
3. **Body** (optional): with `models/reid.onnx` (an OSNet-style person re-ID network), people whose
   face is not visible are linked by appearance, within `REID_WINDOW_MINUTES` only, because clothes
   change between days.
4. Otherwise the person gets a new ID.

An identity that is on screen on a camera cannot be given to a second track on the same camera.
Two identities seen together in one frame are recorded as different people and are never merged.

## Duplicate and inconsistency checks

| Kind | What it means | Alert |
|---|---|---|
| `duplicate_id` | Two IDs with similar face signatures (>= `IDENTITY_DUPLICATE_THRESHOLD`, 0.45). Queued for review. | no |
| `auto_merged` | Similarity >= `IDENTITY_AUTOMERGE_THRESHOLD` (0.60), or the same enrolled person under two IDs: merged automatically, logged. | no |
| `identity_clash` | The same enrolled person recognised twice in one frame (look-alike, misidentification, photo held up). | high |
| `simultaneous` | One identity on two cameras at once that are more than `IDENTITY_OVERLAP_M` (40 m) apart. Cameras without a GPS position give a low-severity `simultaneous_unverified` event instead. | high |
| `impossible_travel` | Camera A then camera B faster than `IDENTITY_MAX_SPEED_MPS` (8 m/s). | high |
| `wearable_mismatch` | A wearable assigned to person A moves with a track the cameras recognise as person B. | high |
| `wearer_conflict` | One person's two wearables are more than 200 m apart. | medium |
| `device_clone` | Two network addresses keep taking over the same device link (A, B, A, B). A single Wi-Fi to mobile-data hand-over never counts. | high |
| duplicate enrolment | Enrolling a face that matches an enrolled person, or photos of different people in one enrolment, is refused with 409 unless forced. `GET /api/persons/duplicates` lists existing pairs. | n/a |

Every conflict is stored (`identity_conflicts` table), shown on **Identities > Duplicates &
conflicts**, and published as an event with category `identity`. Operators answer with
**Same person, merge**, **Different people** (never linked or merged again) or **Dismiss**.

## Operator tools

* Name an identity without enrolling it (the label shows on the live overlay).
* **Enrol for face recognition**: the face samples collected on camera become the enrolment; no
  photo upload is needed. Duplicate enrolments are refused unless confirmed.
* **Merge** selected identities (the oldest ID survives; old IDs keep resolving to it).
* **Split**: tick sightings that are someone else; they move to a new ID marked as a different person.
* **Forget**: deletes the identity, its face signature, sightings and thumbnails (privacy requests).

## Measuring accuracy

`backend/scripts/benchmark_identity.py` runs on the research PC:

```
python scripts/benchmark_identity.py --download   # LFW from the public figshare mirror, no login
python scripts/benchmark_identity.py
```

It reports LFW face verification accuracy (standard 6000-pair, 10-fold protocol, plus accuracy at
the live thresholds and TAR at FAR 0.1%), and an identity-assignment simulation where every LFW
person with 4+ photos walks past 6 cameras: identification accuracy, B-cubed precision/recall/F1,
IDs per person, false merges, and how many duplicate IDs the scan merged or flagged correctly.
Results go to `backend/benchmarks/identity_results.json`.

### Results (research PC, RX 6600 DirectML, 2026-12-09)

| Measure | Result |
|---|---|
| LFW verification, 10-fold (ArcFace R50 buffalo_l) | **99.47% ± 0.31%** |
| LFW accuracy at the live match threshold 0.40 | 99.12% |
| TAR at FAR 0.1% | 98.97% |
| Identity assignment, 608 people / 3221 sightings / 6 cameras | **99.91%** identification accuracy, B-cubed F1 0.999 |
| IDs holding two different people | 0 |
| IDs per person after the duplicate scan | 1.005 |
| Auto-merges correct | 1 / 1 |

Genuine-pair similarity 5th percentile 0.503, impostor 99th percentile 0.142. At the first
review threshold (0.42) 3 of 6 "possible duplicate" flags were wrong, so it was raised to 0.45.
Runtime 6 min at ~37 images/s.
