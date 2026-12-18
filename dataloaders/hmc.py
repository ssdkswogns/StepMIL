"""HMC sleep staging (Alvarez-Estevez & Rijsman, 2021): overnight polysomnography, one scorer.

Four EEG derivations, chin EMG and two EOG channels are decimated from 256 to 32 Hz. A bag
covers 60 scoring epochs (30 min) and an instance is a single signal sample: the stage of a
30 s epoch is repeated over its samples, so the model receives no epoch grid. Windows that
contain an unscored epoch are dropped. The split is recording-disjoint.

The experiments use the first 40 recordings of the database (SN001 to SN041; there is no
SN014).

Expected layout: the PhysioNet ``hmc-sleep-staging`` recordings, ``<root>/SN001.edf`` and
``<root>/SN001_sleepscoring.txt``, ... Requires the ``pyedflib`` package.
"""
import os
from typing import Dict, List, Tuple

import numpy as np

from dataloaders.base import WindowBags, decimate_mean

FS = 256.0
DECIMATE = 8
EPOCH_SEC = 30
EPOCH_SAMPLES = int(FS * EPOCH_SEC) // DECIMATE
N_RECORDINGS = 40
CHANNELS = ("EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EMG chin", "EOG E1-M2",
            "EOG E2-M2")
STAGE_MAP = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
CLASS_NAMES = ("W", "N1", "N2", "N3", "REM")


def _read_stages(path: str, n_epochs: int) -> np.ndarray:
    """Stage per 30 s epoch in 0..4, -1 where unscored, from the sleep-scoring annotation file."""
    y = np.full(n_epochs, -1, dtype=np.int64)
    with open(path, encoding="latin-1") as fh:
        next(fh, None)
        for line in fh:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5 or not parts[4].startswith("Sleep stage"):
                continue
            code = parts[4].replace("Sleep stage", "").strip()
            if code not in STAGE_MAP:
                continue
            try:
                epoch = int(round(float(parts[2]) / EPOCH_SEC))
            except ValueError:
                continue
            if 0 <= epoch < n_epochs:
                y[epoch] = STAGE_MAP[code]
    return y


def load_recording(root: str, sid: str) -> Tuple[np.ndarray, np.ndarray]:
    """``(x [n_epochs * EPOCH_SAMPLES, 7] float32, y [n_epochs] int64)``, cached next to the EDF."""
    cache = os.path.join(root, f"{sid}_d{DECIMATE}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["x"], d["y"]

    import pyedflib
    f = pyedflib.EdfReader(os.path.join(root, f"{sid}.edf"))
    labels = [f.getLabel(i) for i in range(f.signals_in_file)]
    x = np.stack([f.readSignal(labels.index(c)).astype(np.float32) for c in CHANNELS], axis=1)
    f.close()

    x = decimate_mean(x, DECIMATE)
    n_epochs = len(x) // EPOCH_SAMPLES
    x = x[: n_epochs * EPOCH_SAMPLES]
    y = _read_stages(os.path.join(root, f"{sid}_sleepscoring.txt"), n_epochs)
    np.savez(cache, x=x, y=y, epoch_samples=EPOCH_SAMPLES)
    return x, y


def build_hmc(root: str, epochs_per_bag: int = 60, split_seed: int = 0, n_val: int = 6,
              n_test: int = 8):
    """``(train, val, test, meta)``. Only the evaluation splits expose timestep labels."""
    recs = sorted(f[:-4] for f in os.listdir(root)
                  if f.endswith(".edf") and "sleepscoring" not in f)
    order = recs[:N_RECORDINGS]
    np.random.RandomState(split_seed).shuffle(order)
    splits: Dict[str, List[str]] = {"test": order[:n_test],
                                    "val": order[n_test:n_test + n_val],
                                    "train": order[n_test + n_val:]}

    def recordings(names):
        out = {}
        for sid in names:
            x, y = load_recording(root, sid)
            out[sid] = (x, np.repeat(y.astype(np.int8), EPOCH_SAMPLES), None)
        return out

    n_classes = len(CLASS_NAMES)
    window = epochs_per_bag * EPOCH_SAMPLES
    train = WindowBags(recordings(splits["train"]), n_classes, window, drop_unlabelled=True)
    val = WindowBags(recordings(splits["val"]), n_classes, window, stats=train.stats(), dense=True,
                     drop_unlabelled=True)
    test = WindowBags(recordings(splits["test"]), n_classes, window, stats=train.stats(),
                      dense=True, drop_unlabelled=True)
    meta = {"n_classes": n_classes, "class_names": list(CLASS_NAMES),
            "n_channels": train.n_channels, "seq_len": window, "fs": FS / DECIMATE,
            "background": False, "splits": splits}
    return train, val, test, meta
