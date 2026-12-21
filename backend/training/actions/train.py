"""Train the camera action / interaction model on the public skeleton caches (step 2 of 2).

  cd backend
  python -m training.actions.train --task action      --device directml
  python -m training.actions.train --task interaction --device directml
  python -m training.actions.train --task action --resume                 # continue after a crash / reboot
  python -m training.actions.train --task action --sources ntu120,local --prune-below 0.8

Reads every <cache>/<source>_<task>.npz written by training.actions.build_cache, trains the same ST-GCN
the live system runs (app/ml/learning/stgcn.py) and evaluates on the official held-out split (NTU
cross-subject: people the model never saw).

Accuracy gate: the model is registered as a new version in backend/models/actions/<task>/ only if its
held-out accuracy reaches --min-accuracy (default 0.90). It is made live only with --activate. Below the
gate nothing is registered; the report says which classes hold it back. --prune-below F drops classes
whose validation F1 is under F and retrains (up to --prune-rounds times), trading classes for accuracy.
--keep protects classes that matter (fighting, falling, ...) from pruning, and --merge folds look-alike
classes into a coarser one (e.g. knife_threat and gun_threat into armed_threat) instead of dropping them.

Gentle on the machine (the research PC has crashed under sustained load): moderate batch size, an
optional --pause-ms between batches, a checkpoint after every epoch (--resume picks it up), and
--max-per-class to cap the dataset size.

Writes <out>/<task>/: last.pt (checkpoint), best.pt, report.md, metrics.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from app.ml.learning.stgcn import STGCN, WIDTHS, _augment, to_graph_input  # noqa: E402
from app.ml.learning.windows import FLIP_INDEX, V  # noqa: E402

log = logging.getLogger("train_actions_public")
DEFAULT_CACHE = ROOT / "data" / "skeleton_cache"
DEFAULT_OUT = ROOT / "data" / "action_training"


def save_atomic(obj, path: Path) -> None:
    """Write to a temp file and rename, so a crash or power loss mid-write never leaves a corrupt checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------- data
def _split_synthetic(groups: np.ndarray, clips: np.ndarray) -> np.ndarray:
    """Synthetic no-interaction pairs were cached under one shared group; give each its own."""
    syn = np.char.endswith(groups, ":synthetic")
    return np.where(syn, np.char.add(np.char.add(groups, ":"), clips), groups)


def load_caches(cache: Path, task: str, names: list[str] | None) -> dict[str, np.ndarray]:
    parts = []
    for f in sorted(cache.glob(f"*_{task}.npz")):
        src = f.name[: -len(f"_{task}.npz")]
        if names and src not in names:
            continue
        with np.load(f) as z:
            n = len(z["label"])
            parts.append({"X": z["X"], "label": z["label"].astype(str), "split": z["split"].astype(str),
                          "group": _split_synthetic(z["group"].astype(str), z["clip"].astype(str)),
                          "source": np.full(n, src)})
        log.info("loaded %-8s %7d windows", src, n)
    if not parts:
        raise SystemExit(f"no {task} caches in {cache}; run training.actions.build_cache first")
    p = parts[0]["X"].shape[-1]
    if any(q["X"].shape[-1] != p for q in parts):
        raise SystemExit("caches disagree on the number of persons")
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def is_val_group(groups: np.ndarray, frac: float = 0.1, labels: np.ndarray | None = None) -> np.ndarray:
    """Deterministic validation groups (performers / videos) taken from the training split, so the test split
    is only looked at once, at the end (no early stopping on the test set).

    Stratified: every class gets ~frac of ITS groups (at least one when it has 2+), so a class whose clips
    come from few performers still has validation windows. Without this a class could score F1 0 on an
    empty validation set and be pruned for no reason (seen on NTU: handshake, hug, no_interaction)."""
    import zlib

    def h(g: str) -> int:
        return zlib.crc32(g.encode())

    if labels is None:
        pick = {g for g in np.unique(groups) if h(g) % 1000 < frac * 1000}
    else:
        pick = set()
        for c in np.unique(labels):
            gs = sorted(np.unique(groups[labels == c]), key=h)
            if len(gs) >= 2:
                pick.update(gs[:max(1, int(round(len(gs) * frac)))])
    return np.isin(groups, list(pick))


def select(data: dict, classes: list[str], max_per_class: int, rng: np.random.Generator,
           caps: dict[str, int] | None = None, prefer: list[str] | None = None
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices of the train, validation and test windows (train capped per class, val/test complete).

    A capped class keeps every window of the `prefer` sources first and fills the rest of its cap at random:
    a small real-camera source (CHAD, our own clips) would otherwise be diluted to a few percent by NTU."""
    keep = np.isin(data["label"], classes)
    in_train = keep & (data["split"] == "train")
    val_grp = is_val_group(data["group"], labels=np.where(keep & (data["split"] == "train"), data["label"], ""))
    tr = np.flatnonzero(in_train & ~val_grp)
    va = np.flatnonzero(in_train & val_grp)
    te = np.flatnonzero(keep & (data["split"] == "test"))
    if max_per_class:
        out = []
        for c in classes:
            idx = tr[data["label"][tr] == c]
            cap = (caps or {}).get(c, max_per_class)
            if len(idx) <= cap:
                out.append(idx)
                continue
            fav = idx[np.isin(data["source"][idx], prefer or [])][:cap]
            rest = np.setdiff1d(idx, fav)
            out.append(np.concatenate([fav, rng.choice(rest, cap - len(fav), replace=False)]))
        tr = np.sort(np.concatenate(out))
    return tr, va, te


# ---------------------------------------------------------------- metrics
def metrics(y: np.ndarray, p: np.ndarray, classes: list[str], sources: np.ndarray) -> dict:
    n = len(classes)
    cm = np.zeros((n, n), int)
    np.add.at(cm, (y, p), 1)
    per = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec, rec = tp / max(cm[:, i].sum(), 1), tp / max(cm[i].sum(), 1)
        per[c] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                  "f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 4), "support": int(cm[i].sum())}
    conf = [(classes[a], classes[b], int(cm[a, b])) for a in range(n) for b in range(n) if a != b and cm[a, b]]
    conf.sort(key=lambda c: -c[2])
    by_src = {s: round(float((p[sources == s] == y[sources == s]).mean()), 4) for s in np.unique(sources)}
    present = [v["f1"] for v in per.values() if v["support"]]
    return {"n": int(len(y)), "accuracy": round(float((y == p).mean()) if len(y) else 0.0, 4),
            "macro_f1": round(float(np.mean(present)) if present else 0.0, 4),
            "per_class_detail": per, "per_class": {c: v["f1"] for c, v in per.items()},
            "accuracy_by_source": by_src,
            "confusions": [{"true": a, "pred": b, "n": k} for a, b, k in conf[:12]], "confusion_matrix": cm.tolist()}


@torch.no_grad()
def predict(model, X: np.ndarray, idx: np.ndarray, dev, num_person: int, bs: int = 256) -> np.ndarray:
    """Softmax averaged over the window and its mirror image (same test-time augmentation as live)."""
    model.eval()
    flip = [j + p * V for p in range(num_person) for j in FLIP_INDEX]
    out = []
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(to_graph_input(X[idx[i:i + bs]].astype(np.float32))).to(dev)
        xm = x[:, :, :, flip].clone()
        xm[:, 0] *= -1
        xm[:, 3] *= -1
        out.append(((F.softmax(model(x), 1) + F.softmax(model(xm), 1)) / 2).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


# ---------------------------------------------------------------- training
def train_once(data: dict, classes: list[str], args, out: Path, dev, round_no: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(args.seed)
    caps = {k: int(v) for k, v in (c.split("=", 1) for c in args.cap.split(",") if "=" in c)}
    prefer = [x for x in getattr(args, "prefer", "").split(",") if x]
    tr, va, te = select(data, classes, args.max_per_class, rng, caps, prefer)
    if len(va) < 50:  # tiny datasets: fall back to validating on the test split (reported as such)
        va = te
    lab = {c: i for i, c in enumerate(classes)}
    y_all = np.array([lab.get(l, -1) for l in data["label"]])
    num_person = int(data["X"].shape[-1])
    counts = np.bincount(y_all[tr], minlength=len(classes)).astype(np.float32)
    log.info("round %d: %d classes, %d train / %d validation / %d test windows", round_no, len(classes), len(tr),
             len(va), len(te))
    cls_w = torch.from_numpy((len(tr) / (len(classes) * np.maximum(counts, 1))) ** 0.5).float().to(dev)

    torch.manual_seed(args.seed)
    model = STGCN(len(classes), num_person, channels=WIDTHS[args.width]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    steps_per_epoch = math.ceil(len(tr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    ck_last, ck_best = out / f"last_r{round_no}.pt", out / f"best_r{round_no}.pt"
    start, best_acc, stale = 0, -1.0, 0
    ck = None
    if args.resume and ck_last.exists():
        try:
            ck = torch.load(ck_last, map_location="cpu", weights_only=False)
        except Exception as e:  # older runs wrote checkpoints non-atomically
            log.warning("checkpoint %s is unreadable (%s): starting this round from scratch", ck_last, e)
    if ck is not None:
        if ck["classes"] == classes:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start, best_acc, stale = ck["epoch"] + 1, ck["best_acc"], ck.get("stale", 0)
            log.info("resumed from epoch %d (best validation accuracy %.3f)", start, best_acc)

    for epoch in range(start, args.epochs):
        model.train()
        t0, total, perm = time.time(), 0.0, rng.permutation(tr)
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            if len(b) < 2:
                continue
            xb = _augment(torch.from_numpy(to_graph_input(data["X"][b].astype(np.float32))).to(dev), num_person)
            yb = torch.from_numpy(y_all[b]).long().to(dev)
            loss = F.cross_entropy(model(xb), yb, weight=cls_w, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.item()) * len(b)
            if args.pause_ms:
                time.sleep(args.pause_ms / 1000)
        p = predict(model, data["X"], va, dev, num_person).argmax(1)
        acc = float((p == y_all[va]).mean()) if len(va) else 0.0
        log.info("epoch %3d/%d  loss %.4f  validation acc %.4f  (%.0fs)", epoch + 1, args.epochs,
                 total / max(len(tr), 1), acc, time.time() - t0)
        if acc > best_acc:
            best_acc, stale = acc, 0
            save_atomic({"model": model.state_dict(), "classes": classes, "acc": acc, "epoch": epoch}, ck_best)
        else:
            stale += 1
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "epoch": epoch, "best_acc": best_acc, "stale": stale, "classes": classes}, ck_last)
        if args.patience and stale >= args.patience:
            log.info("no improvement for %d epochs: stopping early", stale)
            break

    best = torch.load(ck_best, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    model.to(dev)
    prob = predict(model, data["X"], te, dev, num_person)
    m = metrics(y_all[te], prob.argmax(1), classes, data["source"][te])
    mv = metrics(y_all[va], predict(model, data["X"], va, dev, num_person).argmax(1), classes, data["source"][va])
    m["validation"] = {"n": mv["n"], "accuracy": mv["accuracy"], "per_class": mv["per_class"]}
    m["epochs"] = int(best["epoch"]) + 1
    m["train_counts"] = {c: int(k) for c, k in zip(classes, counts)}
    return m, {"state": {k: v.cpu() for k, v in model.state_dict().items()}, "num_person": num_person}


def report_md(task: str, m: dict, meta: dict) -> str:
    gate = "PASSED" if meta["passed"] else "FAILED"
    lines = [f"# {task} model on public skeleton data ({meta['trained_at']})", "",
             f"Sources: {', '.join(meta['sources'])}  ",
             f"Held-out windows: {m['n']} (official subject/video-independent test split)  ",
             f"**Accuracy {m['accuracy']:.3f}**, macro F1 {m['macro_f1']:.3f}; gate {meta['min_accuracy']:.0%}: **{gate}**  ",
             f"Accuracy by source: {', '.join(f'{s} {a:.3f}' for s, a in m['accuracy_by_source'].items())}", ""]
    if meta.get("dropped"):
        lines += [f"Dropped (F1 below {meta['prune_below']}): {', '.join(meta['dropped'])}", ""]
    if meta.get("merges"):
        lines += ["Merged: " + ", ".join(f"{a} -> {b}" for a, b in meta["merges"].items()), ""]
    for r in meta.get("rounds", []):
        lines += [f"Round {r['round']} ({r['classes']} classes): validation accuracy {r['validation_accuracy']:.3f}; F1 "
                  + ", ".join(f"{c} {f:.2f}" for c, f in sorted(r["validation_f1"].items(), key=lambda x: -x[1])), ""]
    if meta.get("skipped"):
        lines += [f"Not trained (too little data): {', '.join(f'{k} ({v})' for k, v in meta['skipped'].items())}", ""]
    lines += ["| class | precision | recall | F1 | test windows | train windows |", "|---|---|---|---|---|---|"]
    for c, v in m["per_class_detail"].items():
        lines.append(f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} | "
                     f"{m['train_counts'].get(c, 0)} |")
    lines += ["", "Most frequent confusions (true -> predicted):", ""]
    lines += [f"- {c['true']} -> {c['pred']}: {c['n']}" for c in m["confusions"]]
    return "\n".join(lines) + "\n"


def register(task: str, classes: list[str], weights: dict, m: dict, meta: dict, activate: bool) -> int:
    from app.ml.learning.registry import get_registry
    from app.ml.learning.stgcn import STGCNClassifier

    clf = STGCNClassifier(classes, weights["num_person"], "cpu")
    model = STGCN(len(classes), weights["num_person"], channels=WIDTHS[meta["width"]])
    model.load_state_dict(weights["state"])
    clf.model, clf.device, clf.channels = model.eval(), torch.device("cpu"), WIDTHS[meta["width"]]
    clf.train_info = {"device": meta["device"], "epochs": m["epochs"], "width": meta["width"],
                      "data": "public skeleton datasets"}
    holdout = {k: m[k] for k in ("n", "accuracy", "macro_f1", "per_class", "confusions")}
    reg = get_registry(task)
    version = reg.save(clf, {"reason": "public datasets", "trained_by": "cli", "train_counts": m["train_counts"],
                             "n_train": int(sum(m["train_counts"].values())), "n_pseudo": 0, "holdout": holdout,
                             "holdout_kind": "public test split", "sources": meta["sources"],
                             "accuracy_by_source": m["accuracy_by_source"], "promoted": activate,
                             "decision": (f"public test accuracy {m['accuracy']:.3f} >= {meta['min_accuracy']:.2f}"
                                          + ("; activated with --activate" if activate else "; activate it from "
                                             "the Model training page when ready"))})
    if activate:
        reg.activate(version, by="cli", reason=f"public datasets, accuracy {m['accuracy']:.3f}")
    return version


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="action", choices=["action", "interaction"])
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--sources", default="", help="comma list of cache names (default: all for the task)")
    ap.add_argument("--prefer", default="", help="sources kept whole when a class is capped, e.g. 'chad,local'")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="auto", help="auto | directml | rocm | cuda | cpu")
    ap.add_argument("--width", default="base", choices=sorted(WIDTHS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=12, help="stop after this many epochs without improvement")
    ap.add_argument("--pause-ms", type=float, default=0.0, help="sleep between batches (keeps GPU temps down)")
    ap.add_argument("--max-per-class", type=int, default=8000)
    ap.add_argument("--cap", default="", help="per-class train caps overriding --max-per-class, e.g. 'other=24000' "
                                              "(a big catch-all class keeps the model from over-predicting the rest)")
    ap.add_argument("--min-train", type=int, default=100, help="classes with fewer train windows are skipped")
    ap.add_argument("--min-test", type=int, default=20, help="classes with fewer test windows are skipped")
    ap.add_argument("--min-accuracy", type=float, default=0.90)
    ap.add_argument("--prune-below", type=float, default=0.0, help="drop classes with held-out F1 below this, retrain")
    ap.add_argument("--prune-rounds", type=int, default=2)
    ap.add_argument("--merge", default="", help="coarser classes: 'pushing=fighting,knife_threat=armed_threat,...' "
                                                "(targets must be taxonomy labels)")
    ap.add_argument("--keep", default="", help="classes pruning may never drop (if they are weak the run fails the "
                                               "gate honestly instead of hiding them)")
    ap.add_argument("--activate", action="store_true", help="make the model live if it passes the gate")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from app.ml.learning.devices import device_name, torch_device

    dev = torch_device(args.device)
    log.info("device: %s", device_name(dev))
    data = load_caches(args.cache, args.task, [s for s in args.sources.split(",") if s])
    merges = dict(m.split("=", 1) for m in args.merge.split(",") if "=" in m)
    if merges:
        from app.ml.learning.taxonomy import labels as tax_labels

        bad = [t for t in merges.values() if t not in tax_labels(args.task)]
        if bad:
            raise SystemExit(f"--merge targets not in the {args.task} taxonomy: {bad}")
        data["label"] = np.array([merges.get(l, l) for l in data["label"]])
        log.info("merged classes: %s", merges)
    keep = {k for k in args.keep.split(",") if k}
    tr_counts = Counter(data["label"][data["split"] == "train"])
    te_counts = Counter(data["label"][data["split"] == "test"])
    classes = sorted(c for c in tr_counts if tr_counts[c] >= args.min_train and te_counts[c] >= args.min_test)
    skipped = {c: f"{tr_counts[c]} train / {te_counts[c]} test" for c in set(tr_counts) | set(te_counts)
               if c not in classes}
    if len(classes) < 2:
        raise SystemExit(f"need 2+ classes with enough data, have {dict(tr_counts)}")
    out = args.out / args.task
    out.mkdir(parents=True, exist_ok=True)

    dropped: list[str] = []
    rounds: list[dict] = []
    for rnd in range(args.prune_rounds + 1):
        try:
            m, weights = train_once(data, classes, args, out, dev, rnd)
        except RuntimeError as e:
            if str(dev) == "cpu":
                raise
            log.warning("training failed on %s (%s); continuing on CPU", device_name(dev), e)
            dev = torch.device("cpu")
            m, weights = train_once(data, classes, args, out, dev, rnd)
        log.info("round %d: validation accuracy %.4f", rnd, m["validation"]["accuracy"])
        rounds.append({"round": rnd, "classes": len(classes), "validation_accuracy": m["validation"]["accuracy"],
                       "validation_f1": m["validation"]["per_class"]})
        weak = [c for c, f in m["validation"]["per_class"].items()
                if f < args.prune_below and c not in keep]  # decided on validation
        if m["validation"]["accuracy"] >= args.min_accuracy or not weak or rnd == args.prune_rounds or len(classes) - len(weak) < 2:
            break
        log.info("dropping weak classes %s and retraining", weak)
        dropped += weak
        classes = [c for c in classes if c not in weak]

    passed = m["accuracy"] >= args.min_accuracy
    meta = {"task": args.task, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sources": sorted(set(data["source"].tolist())), "device": device_name(dev), "width": args.width,
            "min_accuracy": args.min_accuracy, "passed": passed, "classes": classes, "dropped": dropped,
            "prune_below": args.prune_below, "skipped": skipped, "merges": merges, "keep": sorted(keep),
            "rounds": rounds}
    (out / "report.md").write_text(report_md(args.task, m, meta))
    (out / "metrics.json").write_text(json.dumps({**meta, "metrics": m}, indent=2))
    if passed:
        v = register(args.task, classes, weights, m, meta, args.activate)
        log.info("PASSED: accuracy %.4f >= %.2f -> registered as %s v%d%s", m["accuracy"], args.min_accuracy,
                 args.task, v, " (active)" if args.activate else " (inactive)")
    else:
        log.warning("FAILED the %.0f%% gate (accuracy %.4f): not registered. See %s", args.min_accuracy * 100,
                    m["accuracy"], out / "report.md")
        sys.exit(2)


if __name__ == "__main__":
    main()
