"""LEMUR age regression loader for a frozen, audited local manifest."""
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from ab.nn.transform.age_eval import for_training_transform
from ab.nn.util.age_manifest import SPLITS, audit, read_csv

NORM = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class AgeImages(Dataset):
    def __init__(self, rows, root, transform):
        self.rows = rows
        self.root = Path(root)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor([float(row["age_years"])], dtype=torch.float32)


def loader(transform_fn, task, eval_transform_fn=None):
    rows = read_csv(os.environ["AGE_MANIFEST"])
    return from_rows(rows, transform_fn, eval_transform_fn)


def from_rows(rows, transform_fn, eval_transform_fn=None):
    coverage = audit(rows)
    if coverage["known_subjects_crossing_splits"]:
        raise ValueError("Subject overlap in thesis manifest")
    if 0 < coverage["images_without_subject_id"] < len(rows):
        raise ValueError("Partial identity metadata in thesis manifest")
    if set(coverage["images_per_split"]) != set(SPLITS):
        raise ValueError("Provide train, val and test in the thesis manifest")
    training = transform_fn(NORM)
    evaluation = (eval_transform_fn(NORM) if eval_transform_fn is not None
                  else for_training_transform(training, NORM))
    train, val, test = [
        AgeImages([r for r in rows if r["split"] == split], os.environ["AGE_IMAGE_ROOT"],
                  training if split == "train" else evaluation)
        for split in SPLITS]
    val.held_out_test = test
    test.val_set = val
    return (1,), 0.01, train, test
