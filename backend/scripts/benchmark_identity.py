"""Accuracy benchmark for person identification and duplicate-id detection, on public data.

  python scripts/benchmark_identity.py --download          # fetch LFW (funneled, ~230 MB, no login) into data/datasets/lfw
  python scripts/benchmark_identity.py                     # run both benchmarks, write benchmarks/identity_results.json
  python scripts/benchmark_identity.py --limit-people 200  # quicker run (assignment benchmark only)

1. Face verification, LFW standard protocol (6000 pairs, 10-fold cross-validation, the threshold is
   chosen on 9 folds and scored on the 10th). Also the accuracy at the thresholds the live system
   uses (face recognition and re-ID linking) and TAR at FAR=0.1%. Uses the same detector, alignment
   and embedding model as the live pipeline (app/ml/face.py).

2. Identity assignment (the live re-ID registry, app/ml/reid.py): every LFW person with >= 4 photos
   becomes a person walking past cameras. Their photos are split into sightings (tracks) of 2
   photos each on random cameras, fed to GlobalReID in shuffled time order (as the cameras would),
   then the periodic duplicate scan runs. Reported:
   * identification accuracy: share of sightings whose identity is the person's main identity
     (the id holding most of their sightings) and holds no one else there,
   * B-cubed precision / recall / F1 of the clustering (standard for identity clustering),
   * fragmentation (ids per person) and false merges (ids holding two people),
   * duplicate detection: how many split identities the scan merged or flagged, and how many
     merges / flags were wrong.
   LFW photos come from different days, cameras and lighting, so this is harder than one site.

Run on the research PC (GPU): the ArcFace R50 model embeds ~13k LFW photos once (cached to .npz).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
OUT = BACKEND / "benchmarks" / "identity_results.json"
# public mirrors of LFW used by scikit-learn (figshare, no login)
LFW_ARCHIVE = ("lfw_funneled.tgz", "https://ndownloader.figshare.com/files/5976015")
LFW_PAIRS = ("pairs.txt", "https://ndownloader.figshare.com/files/5976006")
LFW_FALLBACK = ("lfw-deepfunneled.tgz", "http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz")


def fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"get {url} -> {dest}", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def download(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if not (root / LFW_PAIRS[0]).exists():
        fetch(LFW_PAIRS[1], root / LFW_PAIRS[0])
    if find_images(root) is None:
        arch = root / LFW_ARCHIVE[0]
        try:
            if not arch.exists():
                fetch(LFW_ARCHIVE[1], arch)
        except Exception as e:
            print(f"figshare failed ({e}); trying the UMass host")
            arch = root / LFW_FALLBACK[0]
            fetch(LFW_FALLBACK[1], arch)
        print("extracting ...", flush=True)
        with tarfile.open(arch) as t:
            t.extractall(root, filter="data") if sys.version_info >= (3, 12) else t.extractall(root)


def find_images(root: Path) -> Path | None:
    for name in ("lfw_funneled", "lfw-deepfunneled", "lfw", "lfw_deepfunneled"):
        p = root / name
        if p.is_dir() and any(p.iterdir()):
            return p
    return None


def read_pairs(path: Path) -> list[list[tuple[str, int, str, int, bool]]]:
    """pairs.txt: header '10 300', then per fold 300 matched (name i j) and 300 mismatched (n1 i n2 j)."""
    lines = path.read_text().split("\n")
    folds_n, per = map(int, lines[0].split())
    rows = [ln.split() for ln in lines[1:] if ln.strip()]
    folds, k = [], 0
    for _ in range(folds_n):
        fold = []
        for _ in range(per):
            n, i, j = rows[k]; k += 1
            fold.append((n, int(i), n, int(j), True))
        for _ in range(per):
            n1, i, n2, j = rows[k]; k += 1
            fold.append((n1, int(i), n2, int(j), False))
        folds.append(fold)
    return folds


def img_path(images: Path, name: str, idx: int) -> Path:
    return images / name / f"{name}_{idx:04d}.jpg"


def embed_all(images: Path, paths: list[Path], cache: Path) -> dict[str, np.ndarray]:
    import cv2

    from app.ml.face import get_face_recognizer
    rec = get_face_recognizer()
    if not rec.available:
        sys.exit("Face models not installed: python scripts/download_models.py")
    model = rec.model_name
    out: dict[str, np.ndarray] = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["model"]) == model:
            out = {k: z[k] for k in z.files if k != "model"}
    todo = [p for p in paths if str(p.relative_to(images)) not in out]
    t0 = time.time()
    for n, p in enumerate(todo, 1):
        img = cv2.imread(str(p))
        emb = rec.embed_largest(img, strict=False) if img is not None else None
        if emb is not None:
            out[str(p.relative_to(images))] = (emb / (np.linalg.norm(emb) + 1e-9)).astype(np.float32)
        if n % 500 == 0:
            print(f"  embedded {n}/{len(todo)}  ({n / (time.time() - t0):.1f} img/s)", flush=True)
    if todo:
        np.savez_compressed(cache, model=np.array(model), **out)
    print(f"face model {model}: {len(out)} embeddings ({len(paths) - len(out)} photos without a usable face)")
    return out


# ---------- 1. LFW verification ----------
def verification(images: Path, pairs: Path, emb: dict[str, np.ndarray], live_thr: float, reid_thr: float) -> dict:
    folds = read_pairs(pairs)
    sims, labels, fold_ids, missing = [], [], [], 0
    for f, fold in enumerate(folds):
        for n1, i, n2, j, same in fold:
            a = emb.get(str(img_path(images, n1, i).relative_to(images)))
            b = emb.get(str(img_path(images, n2, j).relative_to(images)))
            if a is None or b is None:
                missing += 1
                s = -1.0  # no face found: counted as "different" (an honest failure, not skipped)
            else:
                s = float(a @ b)
            sims.append(s); labels.append(same); fold_ids.append(f)
    sims, labels, fold_ids = np.array(sims), np.array(labels), np.array(fold_ids)
    grid = np.arange(-0.2, 1.0, 0.005)
    accs, thrs = [], []
    for f in range(len(folds)):
        tr, te = fold_ids != f, fold_ids == f
        train_acc = [((sims[tr] >= t) == labels[tr]).mean() for t in grid]
        t = grid[int(np.argmax(train_acc))]
        thrs.append(float(t)); accs.append(float(((sims[te] >= t) == labels[te]).mean()))
    neg = np.sort(sims[~labels])[::-1]
    far_thr = float(neg[max(0, int(len(neg) * 0.001) - 1)])
    return {"protocol": "LFW 6000 pairs, 10-fold", "accuracy_mean": round(float(np.mean(accs)), 4),
            "accuracy_std": round(float(np.std(accs)), 4), "fold_thresholds": [round(t, 3) for t in thrs],
            "pairs_without_face": missing,
            "accuracy_at_live_threshold": {"threshold": live_thr, "accuracy": round(float(((sims >= live_thr) == labels).mean()), 4)},
            "accuracy_at_reid_threshold": {"threshold": reid_thr, "accuracy": round(float(((sims >= reid_thr) == labels).mean()), 4)},
            "tar_at_far_0.1pct": {"threshold": round(far_thr, 3), "tar": round(float((sims[labels] > far_thr).mean()), 4)},
            "genuine_similarity_p5": round(float(np.percentile(sims[labels & (sims > -1)], 5)), 3),
            "impostor_similarity_p99": round(float(np.percentile(sims[~labels & (sims > -1)], 99)), 3)}


# ---------- 2. identity assignment ----------
class _NoBody:
    session = None

    def __call__(self, crops):
        return []


def assignment(images: Path, emb: dict[str, np.ndarray], limit_people: int | None, cameras: int, seed: int) -> dict:
    from app.ml.reid import GlobalReID
    from app.ml.types import Detection
    rnd = random.Random(seed)
    by_person: dict[str, list[np.ndarray]] = defaultdict(list)
    for k, v in sorted(emb.items()):
        by_person[Path(k).parent.name].append(v)
    people = sorted(p for p, v in by_person.items() if len(v) >= 4)
    if limit_people:
        rnd.shuffle(people)
        people = sorted(people[:limit_people])
    sightings = []  # (person, [emb, emb])
    for p in people:
        vs = by_person[p][:]
        rnd.shuffle(vs)
        for i in range(0, len(vs) - 1, 2):
            sightings.append((p, vs[i:i + 2]))
    rnd.shuffle(sightings)
    reid = GlobalReID(body=_NoBody())
    t, track = time.time() - 86400, 1
    truth: dict[int, str] = {}       # sighting index -> person
    assigned: dict[int, int] = {}    # sighting index -> gid (resolved after the scan)
    for n, (p, vs) in enumerate(sightings):
        dev = rnd.randrange(cameras)
        for k, v in enumerate(vs):
            d = Detection(track_id=track, bbox=(0, 0, 60, 140), conf=0.9, source="face")
            d.face_embedding = v
            reid.observe(dev, f"cam{dev}", [d], None, t + k)
        tr = reid.tracks.get((dev, track))
        assigned[n] = tr.gid if tr and tr.gid else -n - 1  # never linked -> own singleton
        truth[n] = p
        track += 1
        t += 120  # 2 minutes later: earlier tracks have ended (no "seen together" evidence)

    def score(assign: dict[int, int]) -> dict:
        clusters: dict[int, list[int]] = defaultdict(list)
        for n, g in assign.items():
            clusters[g].append(n)
        by_p: dict[str, list[int]] = defaultdict(list)
        for n, p in truth.items():
            by_p[p].append(n)
        prec = np.mean([sum(truth[m] == truth[n] for m in clusters[assign[n]]) / len(clusters[assign[n]]) for n in truth])
        rec = np.mean([sum(assign[m] == assign[n] for m in by_p[truth[n]]) / len(by_p[truth[n]]) for n in truth])
        main = {p: Counter(assign[n] for n in ns).most_common(1)[0][0] for p, ns in by_p.items()}
        owner = {}
        for g, ns in clusters.items():
            owner[g] = Counter(truth[n] for n in ns).most_common(1)[0][0]
        correct = sum(1 for n, p in truth.items() if assign[n] == main[p] and owner[assign[n]] == p)
        mixed = sum(1 for ns in clusters.values() if len({truth[n] for n in ns}) > 1)
        return {"identification_accuracy": round(correct / len(truth), 4),
                "bcubed_precision": round(float(prec), 4), "bcubed_recall": round(float(rec), 4),
                "bcubed_f1": round(float(2 * prec * rec / (prec + rec)), 4),
                "ids_per_person": round(len(clusters) / len(by_p), 3), "ids_holding_two_people": mixed}

    before = score(assigned)
    conflicts = []
    for _ in range(3):  # the live system scans every 30 s; a few rounds settle chains of merges
        reid.scan_duplicates()
        conflicts += reid.drain_conflicts()
    after = score({n: reid.resolve(g) if g > 0 else g for n, g in assigned.items()})
    gid_person: dict[int, Counter] = {}
    for n, g in assigned.items():
        if g > 0:
            gid_person.setdefault(g, Counter())[truth[n]] += 1
    major = {g: c.most_common(1)[0][0] for g, c in gid_person.items()}
    merges = [c for c in conflicts if c["kind"] == "auto_merged"]
    flags = [c for c in conflicts if c["kind"] == "duplicate_id"]
    good = lambda c: major.get(c["identity_a"]) == major.get(c["identity_b"])  # noqa: E731
    return {"people": len(people), "sightings": len(sightings), "cameras": cameras,
            "photos_per_sighting": 2, "before_duplicate_scan": before, "after_duplicate_scan": after,
            "duplicate_detection": {"auto_merges": len(merges), "auto_merges_correct": sum(map(good, merges)),
                                    "flagged_for_review": len(flags), "flags_correct": sum(map(good, flags)),
                                    "flag_scores": sorted([(c["score"], bool(good(c))) for c in flags], reverse=True),
                                    "merge_scores": sorted([(c["score"], bool(good(c))) for c in merges], reverse=True)}}


def main() -> None:
    from app.config import settings
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=settings.data_dir / "datasets" / "lfw")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--limit-people", type=int, default=None)
    ap.add_argument("--cameras", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-verification", action="store_true")
    args = ap.parse_args()
    if args.download:
        download(args.data)
    images = find_images(args.data)
    if images is None or not (args.data / "pairs.txt").exists():
        sys.exit(f"LFW not found in {args.data}: run with --download (or unpack lfw + pairs.txt there)")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from app.ml.face import get_face_recognizer
    rec = get_face_recognizer()
    paths = sorted(images.glob("*/*.jpg"))
    emb = embed_all(images, paths, args.data / "embeddings_cache.npz")
    result = {"date": time.strftime("%Y-%m-%d %H:%M"), "face_model": rec.model_name,
              "live_match_threshold": rec.threshold, "reid_face_threshold": settings.reid_face_threshold,
              "automerge_threshold": settings.identity_automerge_threshold,
              "duplicate_threshold": settings.identity_duplicate_threshold}
    if not args.skip_verification:
        result["verification"] = verification(images, args.data / "pairs.txt", emb, rec.threshold,
                                              settings.reid_face_threshold)
        print(json.dumps(result["verification"], indent=2))
    result["assignment"] = assignment(images, emb, args.limit_people, args.cameras, args.seed)
    print(json.dumps(result["assignment"], indent=2))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
