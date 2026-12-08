"""Download the public datasets that need no login, into one folder (run on the training PC).

  cd backend
  python scripts/download_datasets.py --root D:/datasets --list
  python scripts/download_datasets.py --root D:/datasets                       # everything without a login
  python scripts/download_datasets.py --root D:/datasets --only uci_har,pamap2,hmdb51_2d
  python scripts/download_datasets.py --root D:/datasets --only ntu120_2d --accept-ntu-terms

Downloads resume after an interruption and zips (also zips inside zips) are extracted in place. Datasets
that need a login or a signed agreement are listed with --list and in docs/DATASETS.md; get those by hand.

Layout afterwards (what the training scripts expect):
  <root>/har/...        wearable datasets  -> python -m training.imu.train_har --data <root>/har
  <root>/skeleton/*.pkl skeleton pickles   -> python -m training.actions.build_cache --pkl <root>/skeleton/...
  <root>/urfall/...     UR Fall videos      -> python scripts/import_videos.py --preset urfall ...
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

UCI = "https://archive.ics.uci.edu/static/public"
MMA = "https://download.openmmlab.com/mmaction/v1.0/skeleton/data"
URF = "https://fenix.ur.edu.pl/~mkepski/ds/data"

# name: (sub-folder, [urls], licence / terms, needs explicit acceptance flag)
DATASETS: dict[str, tuple[str, list[str], str, str | None]] = {
    "uci_har": ("har", [f"{UCI}/240/human+activity+recognition+using+smartphones.zip"], "CC BY 4.0", None),
    "pamap2": ("har", [f"{UCI}/231/pamap2+physical+activity+monitoring.zip"], "CC BY 4.0", None),
    "wisdm2019": ("har", [f"{UCI}/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip"],
                  "CC BY 4.0", None),
    "wisdm": ("har", ["https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz"],
              "free for research, cite Kwapisz et al. 2010", None),
    "hmdb51_2d": ("skeleton", [f"{MMA}/hmdb51_2d.pkl"], "HMDB51: CC BY 4.0; skeletons by OpenMMLab (Apache-2.0)", None),
    "ucf101_2d": ("skeleton", [f"{MMA}/ucf101_2d.pkl"], "UCF101: free for research; skeletons by OpenMMLab", None),
    "ntu120_2d": ("skeleton", [f"{MMA}/ntu120_2d.pkl"],
                  "NTU RGB+D release agreement: non-commercial research only, request approved by ROSE Lab", "ntu"),
    "ntu60_2d": ("skeleton", [f"{MMA}/ntu60_2d.pkl"], "same as ntu120_2d (NTU120 already contains NTU60)", "ntu"),
    "urfall": ("urfall", [f"{URF}/urfall-cam0-falls.csv"] + [f"{URF}/fall-{i:02d}-cam0-rgb.zip" for i in range(1, 31)]
               + [f"{URF}/adl-{i:02d}-cam0-rgb.zip" for i in range(1, 41)],
               "free for research, cite Kwolek & Kepski 2014", None),
}
DEFAULT = ["uci_har", "pamap2", "wisdm2019", "wisdm", "hmdb51_2d", "ucf101_2d", "urfall"]

MANUAL = """Need a login, a form or a manual download (see docs/DATASETS.md):
  NTU RGB+D 120 / 60 ... rose1.ntu.edu.sg/dataset/actionRecognition  (institutional email + supervisor; then
                         run with --only ntu120_2d --accept-ntu-terms)
  Kinetics-400 skeleton  openxlab.org.cn/datasets/OpenMMLab/Kinetics400-skeleton (free OpenXLab account)
  MobiAct v2 ........... email bmi@hmu.gr with the signed usage agreement
  UP-Fall .............. sites.google.com/up.edu.mx/har-up (Google Drive; fill in their form)
  RWF-2000 ............. github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection (signed agreement)
  KU-HAR ............... data.mendeley.com/datasets/45f952y38r (no login; press "Download All")
  SisFall .............. original site is offline; ask the authors or use a mirror you trust
  Le2i / Hockey Fight .. Kaggle mirrors (free Kaggle account)
"""


def fetch(url: str, dest: Path, tries: int = 4) -> bool:
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, tries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader/1.0",
                                                       **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                total = int(r.headers.get("Content-Length") or 0) + (have if mode == "ab" else 0)
                done, t0 = (have if mode == "ab" else 0), time.time()
                with open(part, mode) as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\r  {dest.name}: {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            print()
            part.replace(dest)
            return True
        except Exception as e:  # network hiccup: resume
            print(f"\n  {dest.name}: attempt {attempt} failed ({e})")
            time.sleep(3 * attempt)
    return False


def extract(path: Path) -> None:
    """Unzip next to the file, then unzip any zips that came out of it (UCI wraps zips in zips)."""
    if path.suffix == ".zip" and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            z.extractall(path.parent)
        for n in names:
            inner = path.parent / n
            if inner.suffix == ".zip" and inner.exists():
                extract(inner)
    elif path.name.endswith(".tar.gz"):
        import tarfile

        with tarfile.open(path) as t:
            t.extractall(path.parent, filter="data")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--only", default="", help=f"comma list of {', '.join(DATASETS)}")
    ap.add_argument("--accept-ntu-terms", action="store_true",
                    help="you have an approved NTU RGB+D request and accept its release agreement")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for name, (sub, urls, lic, _) in DATASETS.items():
            print(f"{name:11s} -> {sub}/  ({len(urls)} file{'s' if len(urls) > 1 else ''})  {lic}")
        print("\n" + MANUAL)
        return
    names = [n for n in args.only.split(",") if n] or DEFAULT
    failed = []
    for name in names:
        if name not in DATASETS:
            sys.exit(f"unknown dataset {name}")
        sub, urls, lic, gate = DATASETS[name]
        if gate == "ntu" and not args.accept_ntu_terms:
            print(f"skip {name}: needs an approved NTU RGB+D request, then --accept-ntu-terms ({lic})")
            continue
        print(f"{name}  [{lic}]")
        folder = args.root / sub
        folder.mkdir(parents=True, exist_ok=True)
        for url in urls:
            dest = folder / url.rsplit("/", 1)[-1].replace("+", "_")
            if dest.exists():
                print(f"  {dest.name}: already downloaded")
                continue
            if fetch(url, dest):
                try:
                    extract(dest)
                except (zipfile.BadZipFile, OSError) as e:
                    print(f"  {dest.name}: could not extract ({e})")
            else:
                failed.append(url)
    if failed:
        print("\nFailed (try again later; downloads resume):\n  " + "\n  ".join(failed))
    print("\n" + MANUAL)


if __name__ == "__main__":
    main()
