"""DOD-H (Guillot et al., 2020): 25 polysomnography recordings scored by five experts.

Following the dataset's evaluation protocol, bag labels come from a single scorer and the
timestep labels used for evaluation are the majority vote of the other four, so the scorer who
supplied the training labels never appears in the evaluation target. Signals are decimated from
250 to 50 Hz. A bag covers 60 scoring epochs (30 min) and an instance is a single signal
sample: the stage of a 30 s epoch is repeated over its samples. Windows that contain an epoch
left unscored by any scorer are dropped. The split is recording-disjoint.

Expected layout: the tree written by ``scripts/prepare_dodh.py``::

    <root>/manifest.json
    <root>/records/<record>/signal.npy   [n_samples, n_channels] float32
    <root>/records/<record>/labels.npy   [n_scorers, n_epochs] int8, -1 = unscored
"""
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

DECIMATE = 5


def load_manifest(root: str) -> Dict:
    with open(os.path.join(root, "manifest.json")) as f:
        return json.load(f)


def split_records(records: Sequence[str], n_val: int = 5, n_test: int = 5,
                  seed: int = 0) -> Dict[str, List[str]]:
    """Recording-disjoint split, deterministic in ``seed`` and independent of file order."""
    order = np.array(sorted(records))
    np.random.RandomState(seed).shuffle(order)
    return {"test": sorted(order[:n_test].tolist()),
            "val": sorted(order[n_test:n_test + n_val].tolist()),
            "train": sorted(order[n_test + n_val:].tolist())}


def _consensus(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Majority vote over scorers, ties to the lowest stage index. [n_scorers, n_epochs] -> [n_epochs]."""
    n_scorers, n_epochs = labels.shape
    counts = np.zeros((n_epochs, n_classes), dtype=np.float32)
    for s in range(n_scorers):
        counts[np.arange(n_epochs), labels[s]] += 1.0
    return counts.argmax(axis=1).astype(np.int64)


class DODHBags(Dataset):
    """Non-overlapping windows of one recording as bags of signal samples.

    Items are dicts with ``x`` [seq_len, n_channels] and ``y_bag`` [n_classes], plus ``y_dense``
    [seq_len] when ``dense`` is set. Signals are standardised per bag and per channel with the
    median and interquartile range, so no statistic is shared across splits.
    """

    def __init__(self, root: str, records: Sequence[str], scorer: int = 0,
                 epochs_per_bag: int = 60, dense: bool = False) -> None:
        super().__init__()
        man = load_manifest(root)
        if man["samples_per_label"] % DECIMATE:
            raise ValueError(f"samples_per_label={man['samples_per_label']} is not a multiple "
                             f"of the decimation factor {DECIMATE}")
        self.n_classes = man["n_classes"]
        self.class_names = man["class_names"]
        self.fs = man["fs"] / DECIMATE
        self.epoch_samples = man["samples_per_label"] // DECIMATE
        self.epochs_per_bag = epochs_per_bag
        self.dense = dense

        held_out = [s for s in range(man["n_scorers"]) if s != scorer]
        self._signals: Dict[str, np.ndarray] = {}
        self.index: List[Tuple[str, int]] = []
        self.y_bag: List[np.ndarray] = []
        self.y_dense: List[np.ndarray] = []

        for rec in records:
            lab = np.load(os.path.join(root, "records", rec, "labels.npy"))
            n_before = len(self.index)
            for start in range(0, lab.shape[1] - epochs_per_bag + 1, epochs_per_bag):
                window = lab[:, start:start + epochs_per_bag]
                if (window < 0).any():
                    continue
                multi_hot = np.zeros(self.n_classes, dtype=np.float32)
                multi_hot[np.unique(window[scorer])] = 1.0
                self.index.append((rec, start))
                self.y_bag.append(multi_hot)
                self.y_dense.append(_consensus(window[held_out], self.n_classes))
            if len(self.index) > n_before:
                sig = np.load(os.path.join(root, "records", rec, "signal.npy"), mmap_mode="r")
                x = np.asarray(sig, dtype=np.float32)
                n_use = (x.shape[0] // DECIMATE) * DECIMATE
                self._signals[rec] = x[:n_use].reshape(-1, DECIMATE, x.shape[1]).mean(axis=1)

        self.n_channels = next(iter(self._signals.values())).shape[1] if self._signals else 0

    def __len__(self) -> int:
        return len(self.index)

    @property
    def seq_len(self) -> int:
        return self.epochs_per_bag * self.epoch_samples

    @staticmethod
    def _standardise(x: np.ndarray) -> np.ndarray:
        centre = np.median(x, axis=0, keepdims=True)
        q75, q25 = np.percentile(x, [75, 25], axis=0, keepdims=True)
        scale = (q75 - q25) / 1.349
        return (x - centre) / np.maximum(scale, 1e-6)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        rec, start = self.index[i]
        lo = start * self.epoch_samples
        x = self._standardise(self._signals[rec][lo:lo + self.seq_len].copy())
        item = {"x": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                "y_bag": torch.from_numpy(self.y_bag[i])}
        if self.dense:
            item["y_dense"] = torch.from_numpy(np.repeat(self.y_dense[i], self.epoch_samples))
        return item


def build_dodh(root: str, scorer: int = 0, epochs_per_bag: int = 60, split_seed: int = 0,
               n_val: int = 5, n_test: int = 5):
    """``(train, val, test, meta)``. Only the evaluation splits expose timestep labels.

    :param scorer: index of the scorer who supplies the bag labels.
    """
    splits = split_records(load_manifest(root)["records"], n_val, n_test, split_seed)
    train = DODHBags(root, splits["train"], scorer, epochs_per_bag)
    val = DODHBags(root, splits["val"], scorer, epochs_per_bag, dense=True)
    test = DODHBags(root, splits["test"], scorer, epochs_per_bag, dense=True)
    meta = {"n_classes": train.n_classes, "class_names": train.class_names,
            "n_channels": train.n_channels, "seq_len": train.seq_len, "fs": train.fs,
            "background": False, "splits": splits}
    return train, val, test, meta
