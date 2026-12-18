"""HARTH (Logacjov et al., 2021): 22 subjects, two tri-axial accelerometers, 12 activities.

Signals are decimated from 50 to 25 Hz. Every timestep carries an activity label, so there is
no background. The split is subject-disjoint.

Expected layout: ``<root>/S006.csv``, ``<root>/S008.csv``, ...
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from dataloaders.base import WindowBags, decimate_first, decimate_mean

FS = 50.0
DECIMATE = 2
SENSOR_COLUMNS = ("back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z")
# HARTH ships non-contiguous integer codes; they are mapped to 0..11 in this order
LABEL_CODES = (1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 130, 140)
CLASS_NAMES = ("walking", "running", "shuffling", "stairs_up", "stairs_down", "standing",
               "sitting", "lying", "cycling_sit", "cycling_stand",
               "cycling_sit_inactive", "cycling_stand_inactive")
CODE_TO_IDX = {c: i for i, c in enumerate(LABEL_CODES)}


def load_subject(root: str, sid: str) -> Tuple[np.ndarray, np.ndarray]:
    """``(x [T, 6] float32, y [T] int64)`` for one subject, cached next to the CSV."""
    cache = os.path.join(root, f"{sid}_d{DECIMATE}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["x"], d["y"]

    import pandas as pd
    df = pd.read_csv(os.path.join(root, f"{sid}.csv"))
    x = df[list(SENSOR_COLUMNS)].to_numpy(dtype=np.float32)
    codes = df["label"].to_numpy()
    unknown = set(np.unique(codes).tolist()) - set(CODE_TO_IDX)
    if unknown:
        raise ValueError(f"{sid}: unknown label codes {sorted(unknown)}")
    y = np.vectorize(CODE_TO_IDX.__getitem__)(codes).astype(np.int64)
    x, y = decimate_mean(x, DECIMATE), decimate_first(y, DECIMATE)
    np.savez(cache, x=x, y=y)
    return x, y


def build_harth(root: str, window: int = 1500, stride: Optional[int] = 750, split_seed: int = 0,
                n_val: int = 3, n_test: int = 4):
    """``(train, val, test, meta)``. Only the evaluation splits expose timestep labels."""
    subjects = sorted(f[:-4] for f in os.listdir(root) if f.endswith(".csv"))
    order = list(subjects)
    np.random.RandomState(split_seed).shuffle(order)
    splits: Dict[str, List[str]] = {"test": order[:n_test],
                                    "val": order[n_test:n_test + n_val],
                                    "train": order[n_test + n_val:]}

    def recordings(names):
        return {s: (*load_subject(root, s), None) for s in names}

    n_classes = len(CLASS_NAMES)
    train = WindowBags(recordings(splits["train"]), n_classes, window, stride)
    val = WindowBags(recordings(splits["val"]), n_classes, window, stats=train.stats(), dense=True)
    test = WindowBags(recordings(splits["test"]), n_classes, window, stats=train.stats(),
                      dense=True)
    meta = {"n_classes": n_classes, "class_names": list(CLASS_NAMES),
            "n_channels": train.n_channels, "seq_len": window, "fs": FS / DECIMATE,
            "background": False, "splits": splits}
    return train, val, test, meta
