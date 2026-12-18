"""HAPT (Reyes-Ortiz et al., 2016): 30 subjects, waist smartphone accelerometer and gyroscope,
six basic activities and six postural transitions.

Signals are decimated from 50 to 25 Hz. ``labels.txt`` marks the sample span of each activity;
the stretches between spans are unlabelled and treated as background (label -1). The test set
is the official 9-subject partition.

Expected layout: ``<root>/RawData/{acc,gyro}_expNN_userMM.txt`` and ``<root>/RawData/labels.txt``.
"""
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from dataloaders.base import WindowBags, decimate_first, decimate_mean

FS = 50.0
DECIMATE = 2
CLASS_NAMES = ("walking", "walking_upstairs", "walking_downstairs", "sitting", "standing",
               "laying", "stand_to_sit", "sit_to_stand", "sit_to_lie", "lie_to_sit",
               "stand_to_lie", "lie_to_stand")
# official partition (Train/subject_id_train.txt and Test/subject_id_test.txt)
TRAIN_SUBJECTS = (1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30)
TEST_SUBJECTS = (2, 4, 9, 10, 12, 13, 18, 20, 24)


def _experiments(root: str) -> List[Tuple[int, int, str, str]]:
    """``(exp_id, user_id, acc_path, gyro_path)`` for every recording."""
    raw = os.path.join(root, "RawData")
    out = []
    for f in sorted(os.listdir(raw)):
        if f.startswith("acc_"):
            # acc_expNN_userMM.txt
            out.append((int(f[7:9]), int(f[14:16]), os.path.join(raw, f),
                        os.path.join(raw, f.replace("acc_", "gyro_"))))
    return out


def _dense_labels(root: str, exp: int, user: int, n: int) -> np.ndarray:
    """Per-sample labels in 0..11, -1 where unlabelled. Spans are inclusive, activity ids 1..12."""
    y = np.full(n, -1, dtype=np.int64)
    with open(os.path.join(root, "RawData", "labels.txt")) as fh:
        for line in fh:
            e, u, act, start, end = (int(v) for v in line.split())
            if e == exp and u == user:
                y[start:end + 1] = act - 1
    return y


def load_experiment(root: str, exp: int, user: int, acc: str,
                    gyro: str) -> Tuple[np.ndarray, np.ndarray]:
    a = np.loadtxt(acc, dtype=np.float32)
    g = np.loadtxt(gyro, dtype=np.float32)
    n = min(len(a), len(g))
    x = np.concatenate([a[:n], g[:n]], axis=1)
    y = _dense_labels(root, exp, user, n)
    return decimate_mean(x, DECIMATE), decimate_first(y, DECIMATE)


def build_hapt(root: str, window: int = 750, stride: Optional[int] = 375, split_seed: int = 0,
               n_val: int = 3):
    """``(train, val, test, meta)``. Validation subjects are drawn from the official train set."""
    train_subjects = list(TRAIN_SUBJECTS)
    np.random.RandomState(split_seed).shuffle(train_subjects)
    splits: Dict[str, List[int]] = {"val": train_subjects[:n_val],
                                    "train": train_subjects[n_val:],
                                    "test": list(TEST_SUBJECTS)}

    def recordings(subjects: Sequence[int]):
        return {f"exp{exp}_user{user}": (*load_experiment(root, exp, user, acc, gyro), None)
                for exp, user, acc, gyro in _experiments(root) if user in set(subjects)}

    n_classes = len(CLASS_NAMES)
    train = WindowBags(recordings(splits["train"]), n_classes, window, stride)
    val = WindowBags(recordings(splits["val"]), n_classes, window, stats=train.stats(), dense=True)
    test = WindowBags(recordings(splits["test"]), n_classes, window, stats=train.stats(),
                      dense=True)
    meta = {"n_classes": n_classes, "class_names": list(CLASS_NAMES),
            "n_channels": train.n_channels, "seq_len": window, "fs": FS / DECIMATE,
            "background": True, "splits": splits}
    return train, val, test, meta
