"""MIT-BIH Arrhythmia Database (Moody & Mark, 2001): two-lead ECG at 360 Hz.

Classes are the AAMI groups N = {N, L, R, e, j}, S = {A, a, J, S}, V = {V, E} and F = {F}.
The database annotates each beat at its R-peak; every sample is labelled with the class of the
beat whose segment contains it, with segment boundaries at the midpoints between consecutive
R-peaks. The four paced recordings (102, 104, 107, 217) are excluded, and windows containing a
Q-group beat (/, f, Q) are dropped. The split is the inter-patient DS1/DS2 protocol of
de Chazal et al. (2004).

Expected layout: the PhysioNet ``mitdb`` records, ``<root>/100.{dat,hea,atr}``, ...
Requires the ``wfdb`` package.
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from dataloaders.base import WindowBags

FS = 360.0
CLASS_NAMES = ("N", "S", "V", "F")
AAMI = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
        "A": 1, "a": 1, "J": 1, "S": 1,
        "V": 2, "E": 2,
        "F": 3}
Q_SYMBOLS = ("/", "f", "Q")
DS1 = ("101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122", "124",
       "201", "203", "205", "207", "208", "209", "215", "220", "223", "230")
DS2 = ("100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210", "212",
       "213", "214", "219", "221", "222", "228", "231", "232", "233", "234")


def load_record(root: str, rec: str) -> Tuple[np.ndarray, np.ndarray]:
    """``(x [T, 2] float32 z-scored per lead, y [T] int64 with -1 on Q-beat samples)``.

    MLII is placed first where the recording has it (record 114 stores it second).
    """
    cache = os.path.join(root, "cache", f"{rec}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["x"], d["y"]

    import wfdb
    record = wfdb.rdrecord(os.path.join(root, rec))
    ann = wfdb.rdann(os.path.join(root, rec), "atr")
    x = record.p_signal.astype(np.float32)
    if "MLII" in record.sig_name and record.sig_name[0] != "MLII":
        x = x[:, ::-1].copy()
    x = (x - x.mean(axis=0, keepdims=True)) / np.maximum(x.std(axis=0, keepdims=True), 1e-6)

    beats = [(s, -1 if sym in Q_SYMBOLS else AAMI[sym])
             for s, sym in zip(ann.sample, ann.symbol) if sym in AAMI or sym in Q_SYMBOLS]
    pos = np.array([b[0] for b in beats])
    lab = np.array([b[1] for b in beats], dtype=np.int64)
    mids = (pos[:-1] + pos[1:]) // 2
    bounds = np.concatenate([[0], mids, [len(x)]])
    y = np.empty(len(x), dtype=np.int64)
    for i in range(len(pos)):
        y[bounds[i]:bounds[i + 1]] = lab[i]

    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, x=x, y=y)
    return x, y


def build_mitbih(root: str, window: int = 3600, stride: Optional[int] = 1800, split_seed: int = 0,
                 n_val: int = 4):
    """``(train, val, test, meta)``: DS1 for training (``n_val`` records held out), DS2 for test."""
    ds1 = list(DS1)
    np.random.RandomState(split_seed).shuffle(ds1)
    splits: Dict[str, List[str]] = {"val": ds1[:n_val], "train": ds1[n_val:], "test": list(DS2)}

    def recordings(names):
        return {rec: (*load_record(root, rec), None) for rec in names}

    n_classes = len(CLASS_NAMES)
    train = WindowBags(recordings(splits["train"]), n_classes, window, stride,
                       drop_unlabelled=True)
    val = WindowBags(recordings(splits["val"]), n_classes, window, stats=train.stats(), dense=True,
                     drop_unlabelled=True)
    test = WindowBags(recordings(splits["test"]), n_classes, window, stats=train.stats(),
                      dense=True, drop_unlabelled=True)
    meta = {"n_classes": n_classes, "class_names": list(CLASS_NAMES),
            "n_channels": train.n_channels, "seq_len": window, "fs": FS,
            "background": False, "splits": splits}
    return train, val, test, meta
