"""Point the app at a throw-away data/models folder before anything imports app.config."""
import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="surv-test-"))
os.environ.update(DATA_DIR=str(_tmp / "data"), MODELS_DIR=str(_tmp / "models"),
                  DATABASE_URL=f"sqlite:///{_tmp / 'test.db'}", ML_ENABLED="false",
                  ACTION_AUTO_RETRAIN_AFTER="0", STGCN_EPOCHS="15")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # test helpers (synth.py)
