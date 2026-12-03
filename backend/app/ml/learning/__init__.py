"""Learned action / interaction recognition with a human-in-the-loop retraining cycle.

windows.py     keypoint-window format and features
classifiers.py gradient boosting + rules baseline;  stgcn.py  ST-GCN graph network
dataset.py     labelled samples (train / holdout split by group)
registry.py    model versions, active pointer, rollback, hot reload
trainer.py     retrain -> evaluate on holdout -> promote only if better
live.py        per-frame recognizers used by the device pipeline
devices.py     CUDA / ROCm / DirectML / CPU selection
"""
