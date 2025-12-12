# dataset.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from sklearn.model_selection import StratifiedKFold

def stratified_kfold_patients(samples, k: int, seed: int):
    """
    Patient-level stratified K-fold.
    Returns: list of (train_samples, test_samples) tuples.
    """
    patient_ids = [s.patient_id for s in samples]
    labels = [s.label for s in samples]

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    folds = []
    for train_idx, test_idx in skf.split(patient_ids, labels):
        train_s = [samples[i] for i in train_idx]
        test_s = [samples[i] for i in test_idx]
        folds.append((train_s, test_s))

    return folds


def stratified_split_patients(
    samples: List[PatientSample],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
):
    """
    Splits EACH CLASS independently:
    train_ratio=0.7 => 70% of each class in train
    """
    rng = random.Random(seed)

    by_class = {}
    for s in samples:
        by_class.setdefault(s.label, []).append(s)

    train, val, test = [], [], []

    for label, cls_samples in by_class.items():
        cls_samples = cls_samples.copy()
        rng.shuffle(cls_samples)

        n = len(cls_samples)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        train.extend(cls_samples[:n_train])
        val.extend(cls_samples[n_train:n_train + n_val])
        test.extend(cls_samples[n_train + n_val:])

    # Shuffle final sets so classes are mixed
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return train, val, test



@dataclass
class PatientSample:
    paths: List[Path]   # length = num_views (7)
    label: int
    patient_id: str     # e.g. "Healthy/1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(img_size: int, split: str) -> transforms.Compose:
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.01),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


def discover_patients(
    root: Path,
    classes: List[str],
    image_order: List[str],
) -> Tuple[List[PatientSample], Dict[str, int]]:
    """
    Builds patient samples: each patient -> 7 ordered image paths.
    Missing images are allowed but will be handled later (we’ll raise unless you prefer placeholders).
    """
    label_to_id = {name: i for i, name in enumerate(classes)}
    samples: List[PatientSample] = []

    for cls_name in classes:
        cls_dir = root / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Class folder not found: {cls_dir}")

        for patient_dir in sorted([p for p in cls_dir.iterdir() if p.is_dir()], key=lambda x: x.name):
            ordered_paths = []
            for fname in image_order:
                ordered_paths.append(patient_dir / fname)

            patient_id = f"{cls_name}/{patient_dir.name}"
            samples.append(PatientSample(paths=ordered_paths, label=label_to_id[cls_name], patient_id=patient_id))

    return samples, label_to_id


def split_patients(
    samples: List[PatientSample],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[PatientSample], List[PatientSample], List[PatientSample]]:
    s = train_ratio + val_ratio + test_ratio
    if not np.isclose(s, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0 (got {s})")

    rng = random.Random(seed)
    idxs = list(range(len(samples)))
    rng.shuffle(idxs)
    samples_shuf = [samples[i] for i in idxs]
    n = len(samples_shuf)

    # floor sizes (so 0.0 => 0)
    n_train = int(np.floor(n * train_ratio))
    n_val   = int(np.floor(n * val_ratio))
    n_test  = int(np.floor(n * test_ratio))

    # distribute leftovers to TRAIN first, then VAL, then TEST
    used = n_train + n_val + n_test
    leftover = n - used
    if leftover > 0:
        n_train += leftover

    train = samples_shuf[:n_train]
    val = samples_shuf[n_train:n_train + n_val]
    test = samples_shuf[n_train + n_val:n_train + n_val + n_test]

    return train, val, test


class MultiImagePatientDataset(Dataset):
    """
    Returns:
      imgs_dict: Dict[str, torch.FloatTensor]  each is [3,H,W]
      label: torch.LongTensor scalar
      patient_id: str
    """
    def __init__(
        self,
        samples: List[PatientSample],
        image_order: List[str],
        img_size: int,
        split: str,
        allow_missing: bool = False,
    ):
        self.samples = samples
        self.image_order = image_order
        self.view_keys = [Path(p).stem for p in image_order]  # ["neutral","smile",...]
        self.transform = build_transforms(img_size, split)
        self.split = split
        self.allow_missing = allow_missing
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> torch.Tensor:
        if not path.exists():
            if self.allow_missing:
                img = Image.new("RGB", (self.img_size, self.img_size), (0, 0, 0))
                return self.transform(img)
            raise FileNotFoundError(f"Missing expected image: {path}")

        img = Image.open(path).convert("RGB")
        return self.transform(img)

    def __getitem__(self, idx: int):
        s = self.samples[idx]

        imgs_dict: Dict[str, torch.Tensor] = {}
        for key, p in zip(self.view_keys, s.paths):
            imgs_dict[key] = self._load_image(p)  # [3,H,W]

        label = torch.tensor(s.label, dtype=torch.long)
        return imgs_dict, label, s.patient_id
