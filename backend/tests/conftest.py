"""Test setup: isolated data dir + SQLite DB, ML camera models disabled (no YOLO download)."""
import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="sss-test-"))
os.environ.setdefault("DATA_DIR", str(_tmp / "data"))
os.environ.setdefault("MODELS_DIR", str(_tmp / "models"))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_tmp / 'test.db'}")
os.environ.setdefault("ML_ENABLED", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
