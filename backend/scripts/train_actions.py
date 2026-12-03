"""Train / evaluate the action or interaction model from the command line (same as "Retrain now").

  python scripts/train_actions.py --task action
  python scripts/train_actions.py --task interaction --archs stgcn --device directml --epochs 120
  python scripts/train_actions.py --task action --activate 3      (roll back / switch to version 3; 0 = rules)
  python scripts/train_actions.py --task action --stats
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="action", choices=["action", "interaction"])
    ap.add_argument("--archs", help="comma list: gbm,stgcn (default from ACTION_MODEL_ARCHS)")
    ap.add_argument("--device", help="auto | directml | rocm | cuda | cpu (default from ACTION_DEVICE)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--activate", type=int, help="make this version live (0 = rules) and exit")
    ap.add_argument("--stats", action="store_true", help="print dataset counts and exit")
    args = ap.parse_args()

    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from app.config import settings
    import app.models  # noqa: F401  (register tables before create_all)
    from app.db import Base, engine

    Base.metadata.create_all(engine)
    if args.archs:
        settings.action_model_archs = args.archs
    if args.device:
        settings.action_device = args.device
    if args.epochs:
        settings.stgcn_epochs = args.epochs

    from app.ml.learning import dataset
    from app.ml.learning.registry import get_registry
    from app.ml.learning.trainer import get_trainer

    if args.stats:
        print(json.dumps(dataset.stats(args.task), indent=2))
        return
    if args.activate is not None:
        get_registry(args.task).activate(args.activate, by="cli", reason="manual activation (cli)")
        print(f"{args.task}: v{args.activate} is now active (a running server picks it up within seconds)")
        return
    res = get_trainer(args.task).run("cli", "cli")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
