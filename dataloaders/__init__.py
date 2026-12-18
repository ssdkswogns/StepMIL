from dataloaders.dodh import build_dodh
from dataloaders.hapt import build_hapt
from dataloaders.harth import build_harth
from dataloaders.hmc import build_hmc
from dataloaders.mitbih import build_mitbih
from dataloaders.opportunity import build_opportunity

#: Batch sizes of Table 5: (training, evaluation).
BATCH_SIZES = {
    "opportunity": (8, 8),
    "dodh": (4, 2),
    "harth": (48, 48),
    "hapt": (96, 96),
    "hmc": (8, 4),
    "mitbih": (32, 32),
}
DATASETS = tuple(BATCH_SIZES)


def build_dataset(name: str, root: str, fold: int = 0, scorer: int = 0):
    """``(train, val, test, meta)`` with the bag construction of Table 5.

    Items are dicts with ``x`` [T, C] and ``y_bag`` [n_classes]. The validation and test splits
    add the timestep labels ``y_dense`` [T]; the training split never exposes them.

    :param fold: leave-one-subject-out fold, OPPORTUNITY only.
    :param scorer: scorer who supplies the bag labels, DOD-H only.
    """
    if name == "opportunity":
        return build_opportunity(root, fold=fold)
    if name == "dodh":
        return build_dodh(root, scorer=scorer)
    if name == "harth":
        return build_harth(root)
    if name == "hapt":
        return build_hapt(root)
    if name == "hmc":
        return build_hmc(root)
    if name == "mitbih":
        return build_mitbih(root)
    raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
