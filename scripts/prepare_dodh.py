r"""Convert the Dreem Open Dataset-Healthy (DOD-H) records into the layout ``dataloaders/dodh.py``
reads::

    <out>/manifest.json
    <out>/records/<record>/signal.npy   [n_samples, n_channels] float32, 250 Hz
    <out>/records/<record>/labels.npy   [n_scorers, n_epochs] int8, -1 = unscored

The h5 records carry only the consensus hypnogram. The five individual scorings come from the
companion repository https://github.com/Dreem-Organization/dreem-learning-evaluation, which
holds one JSON list of epoch labels per scorer and record under ``scorers/dodh``.

    python scripts/prepare_dodh.py --src /path/to/h5 --out /path/to/dodh \
        --scorers_dir dreem-learning-evaluation/scorers/dodh
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from typing import Dict, List, Tuple

import h5py
import numpy as np

CLASS_NAMES = ["W", "N1", "N2", "N3", "REM"]

# Preferred derivations, most wanted first, matched case-insensitively: central, frontal and
# occipital EEG, both EOG channels and the chin EMG. The first ``--n_channels`` found are used.
PREFERRED = [
    "C3_M2", "C3-M2", "C4_M1", "C4-M1",
    "F3_M2", "F3-M2", "F4_M1", "F4-M1", "F3_F4", "F3-F4",
    "O1_M2", "O1-M2", "O2_M1", "O2-M1", "FP1_O1", "FP1-O1", "FP2_O2", "FP2-O2",
    "EOG1", "EOG2", "eog1", "eog2", "EOG_1", "EOG_2",
    "EMG", "emg", "chin", "EMG1",
]


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.rsplit("/", 1)[-1].lower())


def find_signals(h5: h5py.File) -> Dict[str, h5py.Dataset]:
    """Continuous signals of a record, keyed by full path.

    Signals are told apart from the per-epoch hypnogram by length.
    """
    datasets: Dict[str, h5py.Dataset] = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim == 1:
            datasets[name] = obj

    h5.visititems(visit)
    longest = max((d.shape[0] for d in datasets.values()), default=0)
    return {name: d for name, d in datasets.items() if d.shape[0] > longest // 100}


def pick_channels(signals: Dict[str, h5py.Dataset], n_channels: int) -> List[str]:
    """Dataset paths of the montage, in ``PREFERRED`` order."""
    chosen: List[str] = []
    seen = set()
    for want in PREFERRED:
        if len(chosen) >= n_channels:
            break
        for path in sorted(signals):
            if _key(path) == _key(want) and _key(path) not in seen:
                chosen.append(path)
                seen.add(_key(path))
                break
    for path in sorted(signals):
        if len(chosen) >= n_channels:
            break
        if _key(path) not in seen:
            chosen.append(path)
            seen.add(_key(path))
    return chosen


def load_scorer_labels(scorers_dir: str, record: str) -> Tuple[np.ndarray, List[str]]:
    """``([n_scorers, n_epochs] int, scorer names)`` for one record."""
    labels, names = [], []
    for d in sorted(os.listdir(scorers_dir)):
        path = os.path.join(scorers_dir, d, f"{record}.json")
        if os.path.exists(path):
            with open(path) as f:
                labels.append(np.asarray(json.load(f), dtype=np.int64))
            names.append(d)
    if not labels:
        sys.exit(f"no scorer file for record {record} under {scorers_dir} "
                 f"(expected scorer_*/<record>.json)")
    n = min(len(a) for a in labels)
    return np.stack([a[:n] for a in labels]), names


def sampling_rate(h5: h5py.File, signals: Dict[str, h5py.Dataset], channels: List[str]) -> float:
    for c in channels:
        for key in ("fs", "sample_rate", "sampling_frequency", "frequency"):
            if key in signals[c].attrs:
                return float(signals[c].attrs[key])
    # the root ``description`` attribute lists the rate of every channel
    rates = {float(d["fs"]) for d in json.loads(h5.attrs["description"]) if "fs" in d}
    if len(rates) != 1:
        sys.exit(f"cannot determine the sampling rate of {h5.filename}")
    return rates.pop()


def convert_record(path: str, out_dir: str, n_channels: int, epoch_seconds: int,
                   scorers_dir: str) -> Dict[str, object]:
    record = os.path.splitext(os.path.basename(path))[0]
    with h5py.File(path, "r") as f:
        signals = find_signals(f)
        channels = pick_channels(signals, n_channels)
        n_samples = min(signals[c].shape[0] for c in channels)
        x = np.empty((n_samples, len(channels)), dtype=np.float32)
        for i, c in enumerate(channels):
            x[:, i] = np.asarray(signals[c][:n_samples], dtype=np.float32)
        fs = sampling_rate(f, signals, channels)

    y, scorers = load_scorer_labels(scorers_dir, record)
    spl = int(round(fs * epoch_seconds))
    # keep a whole number of epochs so that samples and labels stay aligned
    n_epochs = min(n_samples // spl, y.shape[1])
    x, y = x[: n_epochs * spl], y[:, :n_epochs]

    d = os.path.join(out_dir, "records", record)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "signal.npy"), x)
    np.save(os.path.join(d, "labels.npy"), y.astype(np.int8))
    return {"record": record, "fs": fs, "samples_per_label": spl, "n_epochs": int(n_epochs),
            "n_scorers": int(y.shape[0]), "channels": channels, "scorers": scorers}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=None, help="dodh.zip to extract first")
    ap.add_argument("--src", default=None, help="directory of already-extracted .h5 records")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--scorers_dir", required=True,
                    help="dreem-learning-evaluation/scorers/dodh, holding scorer_*/<record>.json")
    ap.add_argument("--n_channels", type=int, default=6)
    ap.add_argument("--epoch_seconds", type=int, default=30)
    ap.add_argument("--keep_raw", action="store_true", help="keep the h5 files extracted from --zip")
    args = ap.parse_args()

    src, extracted = args.src, None
    if args.zip:
        # extract into a new directory next to --out, so that only files of this run are removed
        parent = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(parent, exist_ok=True)
        src = extracted = tempfile.mkdtemp(prefix="dodh_h5_", dir=parent)
        print(f"extracting {args.zip} -> {src}")
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(src)
    if not src:
        sys.exit("pass --zip or --src")

    # skip the macOS resource-fork stubs (__MACOSX/._*.h5) that the archive carries
    files = sorted(os.path.join(dp, fn) for dp, _, fns in os.walk(src) for fn in fns
                   if fn.endswith(".h5") and not fn.startswith("._") and "__MACOSX" not in dp)
    if not files:
        sys.exit(f"no .h5 files under {src}")

    os.makedirs(args.out, exist_ok=True)
    infos = []
    for i, path in enumerate(files, 1):
        info = convert_record(path, args.out, args.n_channels, args.epoch_seconds,
                              args.scorers_dir)
        infos.append(info)
        print(f"  [{i}/{len(files)}] {info['record'][:8]} {info['n_epochs']:>4} epochs "
              f"fs={info['fs']:.0f} {info['n_scorers']} scorers", flush=True)

    spls = {i["samples_per_label"] for i in infos}
    n_scorers = {i["n_scorers"] for i in infos}
    if len(spls) != 1 or len(n_scorers) != 1:
        sys.exit(f"inconsistent records: samples_per_label={spls} n_scorers={n_scorers}")

    manifest = {
        "records": [i["record"] for i in infos],
        "n_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "fs": float(round(infos[0]["fs"])),
        "samples_per_label": int(spls.pop()),
        "n_scorers": int(n_scorers.pop()),
        "epoch_seconds": args.epoch_seconds,
        "channels": infos[0]["channels"],
        "scorers": infos[0]["scorers"],
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    if extracted and not args.keep_raw:
        shutil.rmtree(extracted, ignore_errors=True)

    total = sum(i["n_epochs"] for i in infos)
    print(f"wrote {args.out}/manifest.json: {len(infos)} records, {total} epochs "
          f"({total * args.epoch_seconds / 3600:.1f} h), fs={manifest['fs']:.0f}, "
          f"{manifest['n_scorers']} scorers")
    print(f"channels: {[c.rsplit('/', 1)[-1] for c in manifest['channels']]}")


if __name__ == "__main__":
    main()
