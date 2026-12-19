<div align="center">

# StepMIL

### From Which to When: Multiple Instance Learning for Temporal Localization in Time Series

**Jaehoon Ahn\*, Giyong Moon\*, Soonmin Hwang†**

Hanyang University

<sub>\* Equal contribution &nbsp;·&nbsp; † Corresponding author</sub>

[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg?logo=githubpages&logoColor=white)](https://iclr2027stepmil.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/XXXX.XXXXX)
[![Conference](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://iclr.cc/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

</div>

Official PyTorch implementation of **StepMIL** (**S**parse **T**emporal **E**vidence and
**P**ropagation for **MIL**), accepted at ICLR 2027.

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Overall architecture of StepMIL">
</p>

## Overview

Multiple instance learning (MIL) trains time series classifiers from annotations that list
*which* classes occur in a sequence. StepMIL extends MIL to temporal localization, which also
requires *when* each class occurs, using the same bag-level annotations. It follows two design
principles.

- **Class-wise sparse evidence selection.** Each class prediction is based on a small fraction
  of timesteps selected separately for that class: the bag score of a class is the average of
  its `k` highest evidence scores.
- **Bag-constrained supervision of unselected instances.** Local Soft-Target Propagation (LSTP)
  builds soft targets restricted to the classes present in the bag and propagates them between
  neighboring timesteps, weighted by a source reliability gate and an edge affinity gate.

Both objectives train one shared cosine evidence head. LSTP is used only during training and
adds no inference cost.

## Results

Means over three seeds on six datasets from human activity recognition, sleep staging and
electrocardiography. All methods share the same InceptionTime encoder, data splits, training
budget and checkpoint-selection rule. See the paper for standard deviations and all metrics.

**Instance macro-F1**

| Method | OPPORTUNITY | DOD-H | HARTH | HAPT | HMC | MIT-BIH |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| MI-Net | .113 | .301 | .567 | .548 | .359 | .269 |
| ABMIL | .115 | .286 | .597 | .561 | .374 | .197 |
| Additive MIL | .111 | .289 | .601 | .556 | .369 | .214 |
| MILLET | .112 | .287 | .586 | .554 | .378 | .222 |
| TimeMIL | .031 | .112 | .123 | .146 | .127 | .183 |
| **StepMIL (Ours)** | **.213** | **.368** | **.611** | **.655** | **.449** | **.362** |

**Cohen's κ** (foreground classes on OPPORTUNITY and HAPT)

| Method | OPPORTUNITY | DOD-H | HARTH | HAPT | HMC | MIT-BIH |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| MI-Net | .250 | .166 | .787 | .751 | .207 | .062 |
| ABMIL | .234 | .145 | .835 | .771 | .229 | .032 |
| Additive MIL | .225 | .150 | .842 | .759 | .225 | .031 |
| MILLET | .228 | .148 | .827 | .770 | .245 | .042 |
| TimeMIL | .027 | .001 | .169 | .207 | .020 | .001 |
| **StepMIL (Ours)** | **.297** | **.318** | **.856** | **.860** | **.327** | **.269** |

**Bag mAP**

| Method | OPPORTUNITY | DOD-H | HARTH | HAPT | HMC | MIT-BIH |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| MI-Net | .638 | .894 | .804 | .954 | .876 | .459 |
| ABMIL | .674 | .897 | .794 | **.965** | .882 | .464 |
| Additive MIL | .650 | .902 | .767 | .958 | .870 | .465 |
| MILLET | .666 | .894 | .799 | .961 | .876 | .468 |
| TimeMIL | .521 | .696 | .803 | .947 | .767 | .493 |
| **StepMIL (Ours)** | **.707** | **.924** | **.852** | .955 | **.916** | **.497** |

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Instance-level predictions on HAPT and MIT-BIH">
</p>

## Installation

```bash
git clone https://github.com/ssdkswogns/StepMIL.git
cd StepMIL
conda create -n stepmil python=3.9 -y
conda activate stepmil
pip install -r requirements.txt
```

The code was tested with Python 3.9 and PyTorch 2.1 on a single NVIDIA RTX A6000 (48 GB).

## Data preparation

Download each dataset from its source and pass its directory as `--data_root`. Bags are
fixed-length windows, instances are individual sampling times, and timestep annotations are
used only for evaluation. Window lengths, strides and batch sizes follow the paper and are set
automatically for each dataset.

| Dataset | `--dataset` | Source | Bag | Classes |
|:--|:--|:--|:--|:--|
| OPPORTUNITY | `opportunity` | [UCI](https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition) | 1,800 (60 s at 30 Hz) | 17 + background |
| DOD-H | `dodh` | [Zenodo](https://zenodo.org/records/15900394), [scorer annotations](https://github.com/Dreem-Organization/dreem-learning-evaluation) | 90,000 (30 min at 50 Hz) | 5 |
| HARTH | `harth` | [UCI](https://archive.ics.uci.edu/dataset/779/harth) | 1,500 (60 s at 25 Hz) | 12 |
| HAPT | `hapt` | [UCI](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions) | 750 (30 s at 25 Hz) | 12 + background |
| HMC | `hmc` | [PhysioNet](https://physionet.org/content/hmc-sleep-staging/) | 57,600 (30 min at 32 Hz) | 5 |
| MIT-BIH | `mitbih` | [PhysioNet](https://physionet.org/content/mitdb/) | 3,600 (10 s at 360 Hz) | 4 |

Expected layout of each `--data_root`:

```text
OpportunityUCIDataset/          # opportunity
└── dataset/
    ├── S1-ADL1.dat ... S4-Drill.dat
    └── label_legend.txt

dodh/                           # dodh, written by scripts/prepare_dodh.py
├── manifest.json
└── records/<record>/{signal.npy,labels.npy}

harth/                          # harth
└── S006.csv ... S029.csv

hapt/                           # hapt
└── RawData/
    ├── acc_exp01_user01.txt ... gyro_exp61_user30.txt
    └── labels.txt

recordings/                     # hmc (the first 40 recordings, SN001 to SN041, are used)
├── SN001.edf ... SN041.edf
└── SN001_sleepscoring.txt ... SN041_sleepscoring.txt

mitdb/                          # mitbih
└── 100.dat, 100.hea, 100.atr ... 234.dat, 234.hea, 234.atr
```

DOD-H ships as h5 records that contain only the consensus hypnogram. Convert them once,
together with the five individual scorings from the companion repository:

```bash
git clone --depth 1 https://github.com/Dreem-Organization/dreem-learning-evaluation.git
python scripts/prepare_dodh.py --zip /path/to/dodh.zip --out /path/to/dodh \
    --scorers_dir dreem-learning-evaluation/scorers/dodh
```

The loaders cache parsed recordings as `.npz` files inside the dataset directory on first use.

## Training

`train.py` trains one model on one dataset with bag labels only, selects the checkpoint by
validation bag mAP, and evaluates it on the test split.

```bash
# StepMIL
python train.py --dataset hapt --data_root /path/to/hapt
python train.py --dataset harth --data_root /path/to/harth
python train.py --dataset mitbih --data_root /path/to/mitdb
python train.py --dataset hmc --data_root /path/to/hmc/recordings
python train.py --dataset opportunity --data_root /path/to/OpportunityUCIDataset --fold 0
python train.py --dataset dodh --data_root /path/to/dodh --scorer 0

# baselines: minet, abmil, additive, millet, timemil
python train.py --dataset hapt --data_root /path/to/hapt --model millet
```

The paper reports three seeds (`--seed 0 1 2`) on every dataset. OPPORTUNITY is evaluated on
four leave-one-subject-out folds (`--fold 0..3`) and DOD-H with each of its five scorers as the
source of bag labels (`--scorer 0..4`):

```bash
for seed in 0 1 2; do
  for fold in 0 1 2 3; do
    python train.py --dataset opportunity --data_root /path/to/OpportunityUCIDataset \
        --seed $seed --fold $fold
  done
done
```

## Repository structure

```text
StepMIL/
├── train.py                 # training and evaluation
├── metrics.py               # bag and instance metrics, checkpoint selection
├── lookahead.py             # Lookahead optimizer
├── models/
│   ├── stepmil.py           # cosine evidence head and class-wise sparse temporal pooling
│   ├── lstp.py              # Local Soft-Target Propagation
│   ├── inceptiontime.py     # shared encoder
│   ├── baselines.py         # MI-Net, ABMIL, Additive MIL, MILLET
│   └── timemil.py           # TimeMIL
├── dataloaders/             # bag construction for the six datasets
└── scripts/
    └── prepare_dodh.py      # DOD-H conversion
```

## Citation

```bibtex
@inproceedings{ahn2027stepmil,
  title     = {From Which to When: Multiple Instance Learning for Temporal Localization in Time Series},
  author    = {Ahn, Jaehoon and Moon, Giyong and Hwang, Soonmin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

This repository builds on the following open-source projects:

- [MILLET](https://github.com/JAEarly/MILTimeSeriesClassification) for the InceptionTime encoder
  and the MIL pooling baselines (Apache-2.0)
- [TimeMIL](https://github.com/xiwenc1/TimeMIL) for the TimeMIL head
- [nystrom-attention](https://github.com/lucidrains/nystrom-attention) for the Nyström attention
  layer (MIT)
- [timm](https://github.com/huggingface/pytorch-image-models) and
  [lookahead.pytorch](https://github.com/alphadl/lookahead.pytorch) for the Lookahead optimizer
  (Apache-2.0)

## License

This project is released under the [Apache License 2.0](LICENSE). Code adapted from
other projects keeps the license of its source, listed above.
