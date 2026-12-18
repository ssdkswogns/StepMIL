"""OPPORTUNITY (Chavarriaga et al., 2013), gestures track: 17 gesture classes from 113
body-worn sensor channels at 30 Hz, four subjects.

NULL is background, not a class: it carries the timestep label -1 and never enters a bag
label, so a window without any gesture has an all-zero bag label. Evaluation is
leave-one-subject-out.

Missing samples are linearly interpolated and recorded in a gap mask. LSTP does not propagate
across a gap, since the signal on both sides of it was filled in rather than measured.

Expected layout: ``<root>/dataset/S1-ADL1.dat``, ..., ``<root>/dataset/label_legend.txt``.
"""
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from dataloaders.base import WindowBags

FS = 30.0
SUBJECTS = (1, 2, 3, 4)
RUNS = ("ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill")

# The 113 body-worn channels (1-indexed columns): 12 accelerometers, the accelerometer,
# gyroscope and magnetometer of the 5 body IMUs, and both shoe IMUs. Object and ambient sensors
# are excluded.
_ACC = list(range(2, 38))
_IMU = [c for start in (38, 51, 64, 77, 90) for c in range(start, start + 9)]
_SHOES = list(range(103, 135))
SENSOR_COLUMNS = _ACC + _IMU + _SHOES
LABEL_COLUMN = 250
LEGEND_TRACK = "ML_Both_Arms"


def gesture_classes(root: str) -> Tuple[Dict[int, int], List[str]]:
    """``(raw label code -> class index, class names)`` from the dataset's legend file.

    Code 0 (NULL) maps to -1.
    """
    codes: Dict[int, str] = {}
    with open(os.path.join(root, "dataset", "label_legend.txt")) as f:
        for line in f:
            m = re.match(r"\s*(\d+)\s+-\s+(\S+)\s+-\s+(.+?)\s*$", line)
            if m and m.group(2) == LEGEND_TRACK:
                codes[int(m.group(1))] = m.group(3)
    mapping = {0: -1}
    mapping.update({code: i for i, code in enumerate(sorted(codes))})
    return mapping, [codes[c] for c in sorted(codes)]


def _interpolate_gaps(x: np.ndarray, gap_threshold: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Fill NaNs per channel by linear interpolation. Returns ``(filled, gap [T] bool)``.

    Channels that are missing for a whole run are zero-filled and ignored by the gap mask. A
    timestep counts as a gap when more than ``gap_threshold`` of the remaining channels are
    missing at once.
    """
    missing = np.isnan(x)
    dead = missing.all(axis=0)
    x[:, dead] = 0.0

    live = ~dead
    frac_missing = missing[:, live].mean(axis=1) if live.any() else np.zeros(len(x))
    gap = frac_missing > gap_threshold

    t = np.arange(len(x))
    for c in np.flatnonzero(live & missing.any(axis=0)):
        bad = np.isnan(x[:, c])
        x[bad, c] = np.interp(t[bad], t[~bad], x[~bad, c])
    return x, gap


def load_run(root: str, subject: int, run: str,
             mapping: Dict[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(x [T, 113] float32, y [T] int64, gap [T] bool)`` for one run, cached as ``.npz``."""
    cache_dir = os.path.join(root, "dataset", "_cache")
    cache = os.path.join(cache_dir, f"S{subject}-{run}_gestures.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["x"], d["y"], d["gap"]

    raw = np.loadtxt(os.path.join(root, "dataset", f"S{subject}-{run}.dat"), dtype=np.float64)
    x, gap = _interpolate_gaps(raw[:, [c - 1 for c in SENSOR_COLUMNS]].copy())
    codes = raw[:, LABEL_COLUMN - 1].astype(np.int64)
    unknown = set(np.unique(codes).tolist()) - set(mapping)
    if unknown:
        raise ValueError(f"S{subject}-{run}: label codes {sorted(unknown)} not in the legend")
    y = np.vectorize(mapping.__getitem__)(codes).astype(np.int64)

    x = x.astype(np.float32)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache, x=x, y=y, gap=gap)
    return x, y, gap


def build_opportunity(root: str, fold: int = 0, window: int = 1800,
                      stride: Optional[int] = None):
    """``(train, val, test, meta)`` for one leave-one-subject-out fold.

    :param fold: 0..3; the held-out subject is the test set and the next subject is the
        validation set.
    """
    test_s = SUBJECTS[fold % len(SUBJECTS)]
    val_s = SUBJECTS[(fold + 1) % len(SUBJECTS)]
    splits = {"train": [s for s in SUBJECTS if s not in (test_s, val_s)],
              "val": [val_s], "test": [test_s]}
    mapping, class_names = gesture_classes(root)

    def recordings(subjects):
        return {f"S{s}-{run}": load_run(root, s, run, mapping) for s in subjects for run in RUNS}

    n_classes = len(class_names)
    train = WindowBags(recordings(splits["train"]), n_classes, window, stride)
    val = WindowBags(recordings(splits["val"]), n_classes, window, stats=train.stats(), dense=True)
    test = WindowBags(recordings(splits["test"]), n_classes, window, stats=train.stats(),
                      dense=True)
    meta = {"n_classes": n_classes, "class_names": class_names,
            "n_channels": train.n_channels, "seq_len": window, "fs": FS,
            "background": True, "splits": splits}
    return train, val, test, meta
