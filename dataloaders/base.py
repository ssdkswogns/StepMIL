"""Bag construction shared by the datasets whose bags are fixed-length windows of a recording."""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

#: name -> (x [T, C] float32, y [T] integer labels, gap [T] bool or None)
Recordings = Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]


class WindowBags(Dataset):
    """Contiguous windows of continuous recordings as bags; an instance is one timestep.

    The bag label is the multi-hot set of classes present in the window. A negative timestep
    label marks a timestep without a class (background or unusable) and never enters the bag
    label.

    Items are dicts with ``x`` [window, C] and ``y_bag`` [n_classes], plus ``y_dense`` [window]
    when ``dense`` is set and ``gap`` [window] when the recordings carry a gap mask.

    :param stride: window stride; defaults to non-overlapping windows.
    :param stats: ``(mean, std)`` for per-channel z-scoring; computed from these recordings when
        omitted, so that evaluation splits can reuse the training statistics.
    :param dense: return per-timestep labels. Never set for the training split.
    :param drop_unlabelled: skip windows that contain a timestep with a negative label.
    """

    def __init__(
        self,
        recordings: Recordings,
        n_classes: int,
        window: int,
        stride: Optional[int] = None,
        stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        dense: bool = False,
        drop_unlabelled: bool = False,
    ) -> None:
        super().__init__()
        self.recordings = recordings
        self.n_classes = n_classes
        self.window = window
        self.dense = dense

        step = stride or window
        self.index: List[Tuple[str, int]] = []
        for key, (x, y, _) in recordings.items():
            for start in range(0, len(x) - window + 1, step):
                if drop_unlabelled and (y[start:start + window] < 0).any():
                    continue
                self.index.append((key, start))

        if stats is None:
            allx = np.concatenate([rec[0] for rec in recordings.values()], axis=0)
            stats = (allx.mean(axis=0, keepdims=True).astype(np.float32),
                     np.maximum(allx.std(axis=0, keepdims=True), 1e-6).astype(np.float32))
        self.mean, self.std = stats

    def __len__(self) -> int:
        return len(self.index)

    @property
    def n_channels(self) -> int:
        return self.mean.shape[1]

    def stats(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.mean, self.std

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        key, start = self.index[i]
        x, y, gap = self.recordings[key]
        sl = slice(start, start + self.window)

        y_win = y[sl]
        y_bag = np.zeros(self.n_classes, dtype=np.float32)
        present = np.unique(y_win)
        y_bag[present[present >= 0]] = 1.0

        item = {"x": torch.from_numpy(np.ascontiguousarray((x[sl] - self.mean) / self.std)),
                "y_bag": torch.from_numpy(y_bag)}
        if self.dense:
            item["y_dense"] = torch.from_numpy(y_win.astype(np.int64))
        if gap is not None:
            item["gap"] = torch.from_numpy(np.ascontiguousarray(gap[sl]))
        return item


def decimate_mean(x: np.ndarray, factor: int) -> np.ndarray:
    """Average consecutive samples, which keeps the low band instead of aliasing onto it."""
    n = (len(x) // factor) * factor
    return x[:n].reshape(-1, factor, x.shape[1]).mean(axis=1).astype(np.float32)


def decimate_first(y: np.ndarray, factor: int) -> np.ndarray:
    """First label of each block; labels are piecewise constant, so this is exact."""
    n = (len(y) // factor) * factor
    return y[:n].reshape(-1, factor)[:, 0]
