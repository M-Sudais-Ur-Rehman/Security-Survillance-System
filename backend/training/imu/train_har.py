"""Train the wearable activity + fall model and export it for the server.

  cd backend
  python -m training.imu.train_har --data D:/datasets/har --out models/har            # all datasets found
  python -m training.imu.train_har --data D:/datasets/har --datasets uci,sisfall,local
  python -m training.imu.train_har --synthetic --epochs 3                            # smoke test, no downloads

The model replaces the live one only if its subject-independent test accuracy reaches --min-accuracy
(default 0.90); otherwise it is written to <out>/rejected/ for inspection and the exit code is 2.

Hardware is picked automatically: NVIDIA CUDA or AMD ROCm (Linux, torch ROCm build) -> "cuda",
AMD/Intel on Windows via torch-directml -> "dml", Apple -> "mps", else CPU. Force with --device.

Evaluation is subject-independent: --test-frac of the subjects of every dataset are held out, so
the reported numbers estimate performance on people the model never saw. Writes:
  <out>/har_tcn.onnx   the model (input "imu" [B,8,128] float32, output "logits" [B,9])
  <out>/har_tcn.json   labels, window, metrics, datasets (read by the server)
  <out>/har_tcn.pt     PyTorch weights (for fine-tuning)
  <out>/report.md      per-class precision / recall / F1 + confusion matrix
After training, POST /api/sensors/models/reload (admin) or restart the server.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # backend/
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from app.ml.imu_signal import CHANNELS, LABELS, TARGET_HZ, WINDOW  # noqa: E402
from training.imu.datasets import load_all, load_synthetic  # noqa: E402
from training.imu.model import HarTCN  # noqa: E402
from training.imu.windows import augment, build  # noqa: E402

log = logging.getLogger("train_har")


def pick_device(name: str):
    if name in ("auto", "cuda") and torch.cuda.is_available():  # also true on ROCm builds
        return torch.device("cuda"), "cuda" if torch.version.hip is None else "rocm"
    if name in ("auto", "dml"):
        try:
            import torch_directml
            return torch_directml.device(), "directml"
        except ImportError:
            if name == "dml":
                raise SystemExit("pip install torch-directml  (Windows, AMD/Intel/NVIDIA GPUs)")
    if name in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), "mps"
    return torch.device("cpu"), "cpu"


def split_subjects(subjects: np.ndarray, sources: np.ndarray, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    test = np.zeros(len(subjects), bool)
    for src in np.unique(sources):
        subs = np.unique(subjects[sources == src])
        if len(subs) < 3:
            continue
        held = rng.choice(subs, max(1, int(round(len(subs) * frac))), replace=False)
        test |= np.isin(subjects, held)
    return test


def metrics(y: np.ndarray, p: np.ndarray, n: int) -> dict:
    cm = np.zeros((n, n), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    per = {}
    for i, lbl in enumerate(LABELS):
        tp = cm[i, i]
        prec = tp / max(cm[:, i].sum(), 1)
        rec = tp / max(cm[i].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        per[lbl] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4), "f1": round(float(f1), 4),
                    "support": int(cm[i].sum())}
    present = [v["f1"] for v in per.values() if v["support"] > 0]
    fall = LABELS.index("fall")
    tn = cm.sum() - cm[fall].sum() - cm[:, fall].sum() + cm[fall, fall]
    return {"accuracy": round(float(np.trace(cm) / max(cm.sum(), 1)), 4),
            "macro_f1": round(float(np.mean(present)) if present else 0.0, 4), "per_class": per,
            "fall_sensitivity": per["fall"]["recall"],
            "fall_specificity": round(float(tn / max(cm.sum() - cm[fall].sum(), 1)), 4),
            "confusion": cm.tolist()}


def evaluate(model, x: np.ndarray, y: np.ndarray, device, bs: int = 512) -> tuple[dict, np.ndarray]:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            preds.append(model(torch.from_numpy(x[i:i + bs]).to(device)).argmax(1).cpu().numpy())
    p = np.concatenate(preds) if preds else np.empty(0, int)
    return metrics(y, p, len(LABELS)), p


def export_onnx(model, path: Path) -> None:
    model = model.to("cpu").eval()
    dummy = torch.zeros(1, CHANNELS, WINDOW)
    torch.onnx.export(model, dummy, str(path), input_names=["imu"], output_names=["logits"],
                      dynamic_axes={"imu": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)


def report_md(m: dict, meta: dict) -> str:
    lines = [f"# HAR model report ({meta['trained_at']})", "",
             f"Datasets: {', '.join(meta['datasets'])}  ", f"Train windows: {meta['train_windows']}, "
             f"test windows: {meta['test_windows']} (subject-independent split)  ",
             f"Accuracy **{m['accuracy']:.3f}**, macro F1 **{m['macro_f1']:.3f}**, fall sensitivity "
             f"**{m['fall_sensitivity']:.3f}**, fall specificity **{m['fall_specificity']:.3f}**  ",
             f"Accuracy gate {meta.get('min_accuracy', 0):.0%}: **{'PASSED' if meta.get('passed_gate') else 'FAILED'}**", "",
             "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for lbl, v in m["per_class"].items():
        lines.append(f"| {lbl} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |")
    lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
              "| | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for lbl, row in zip(LABELS, m["confusion"]):
        lines.append(f"| **{lbl}** | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--datasets", default="", help="comma list of uci,wisdm,kuhar,sisfall,mobiact,pamap2,wisdm2019,upfall,local (default all)")
    ap.add_argument("--synthetic", action="store_true", help="use generated signals (pipeline smoke test only)")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "har")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "mps", "cpu"])
    ap.add_argument("--finetune", type=Path, help="start from these .pt weights")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-accuracy", type=float, default=0.90,
                    help="only install the model (into --out) if held-out accuracy reaches this; else it stays in "
                         "<out>/rejected/ and the exit code is 2")
    ap.add_argument("--merge-static", action="store_true",
                    help="train standing/sitting/lying as one 'still' class (stored as standing); the server then "
                         "takes the posture from the per-wearer gravity calibration. Phone placement differs too "
                         "much between datasets for a model to learn posture from tilt.")
    ap.add_argument("--pause-ms", type=float, default=0.0, help="sleep between batches (keeps GPU temps down)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    segs = list(load_synthetic()) if args.synthetic else load_all(args.data, [d for d in args.datasets.split(",") if d])
    if not segs:
        raise SystemExit(f"No datasets found under {args.data}. See training/imu/README.md")
    data = build(segs)
    x, y = data["x"], data["y"]
    if args.merge_static:
        y = np.where(np.isin(y, [LABELS.index("sitting"), LABELS.index("lying")]), LABELS.index("standing"), y)
    test = split_subjects(data["subject"], data["source"], args.test_frac, args.seed)
    xtr, ytr, xte, yte = x[~test], y[~test], x[test], y[test]
    counts = np.bincount(ytr, minlength=len(LABELS))
    log.info("windows: train %d, test %d; per class %s", len(xtr), len(xte), dict(zip(LABELS, counts.tolist())))

    device, dev_name = pick_device(args.device)
    log.info("training on %s", dev_name)
    model = HarTCN(CHANNELS, len(LABELS))
    if args.finetune:
        model.load_state_dict(torch.load(args.finetune, map_location="cpu"))
    model.to(device)
    # class-balanced loss (falls and jumps are rare compared with walking)
    w = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1)) ** 0.5, 0.0)
    w = w / w[counts > 0].mean()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32).to(device), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    steps = max(1, args.epochs * int(np.ceil(len(xtr) / args.batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    best, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(xtr))
        t0, total = time.time(), 0.0
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            xb = torch.from_numpy(augment(xtr[idx], rng)).to(device)
            yb = torch.from_numpy(ytr[idx]).long().to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
            if args.pause_ms:
                time.sleep(args.pause_ms / 1000)
        m, _ = evaluate(model, xte, yte, device) if len(xte) else ({"macro_f1": 0.0, "accuracy": 0.0}, None)
        log.info("epoch %2d  loss %.4f  test acc %.3f  macro-F1 %.3f  (%.1fs)", epoch + 1, total / len(xtr),
                 m["accuracy"], m["macro_f1"], time.time() - t0)
        if m["macro_f1"] >= best:
            best, best_state = m["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    final, _ = evaluate(model.to(device), xte, yte, device) if len(xte) else (metrics(ytr[:0], ytr[:0], len(LABELS)), None)
    passed = args.synthetic or final["accuracy"] >= args.min_accuracy
    dest = args.out if passed else args.out / "rejected"
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, dest / "har_tcn.pt")
    export_onnx(model, dest / "har_tcn.onnx")
    meta = {"labels": LABELS, "hz": TARGET_HZ, "window": WINDOW, "channels": CHANNELS,
            "channel_names": ["ax_g", "ay_g", "az_g", "gx_rad_s", "gy_rad_s", "gz_rad_s", "acc_norm_g", "gyro_norm_rad_s"],
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "device": dev_name,
            "datasets": sorted(set(data["source"].tolist())), "train_windows": int(len(xtr)),
            "test_windows": int(len(xte)), "metrics": {k: v for k, v in final.items() if k != "confusion"},
            "synthetic": bool(args.synthetic), "min_accuracy": args.min_accuracy, "passed_gate": bool(passed),
            "static_merged": bool(args.merge_static)}
    (dest / "har_tcn.json").write_text(json.dumps(meta, indent=2))
    (dest / "report.md").write_text(report_md(final, meta))
    if passed:
        log.info("saved %s (accuracy %.3f, macro-F1 %.3f, fall sensitivity %.3f)", dest / "har_tcn.onnx",
                 final["accuracy"], final["macro_f1"], final["fall_sensitivity"])
    else:
        log.warning("accuracy %.3f is below the %.0f%% gate: NOT installed; candidate kept in %s",
                    final["accuracy"], args.min_accuracy * 100, dest)
        sys.exit(2)

if __name__ == "__main__":
    main()
