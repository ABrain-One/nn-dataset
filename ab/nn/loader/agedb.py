"""Frozen subject-disjoint AgeDB split. Reads only prepared local files."""
import os

from torchvision import transforms as T

from ab.nn.loader.agemanifest import from_rows
from ab.nn.util.agedb_prepare import frozen_rows


def mobileage_eval(norm):
    # Pillow's RGB resize in the archived ONNX conversion uses bicubic interpolation.
    return T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                      T.ToTensor(), T.Normalize(*norm)])


def loader(transform_fn, task, eval_transform_fn=None):
    rows = frozen_rows(os.environ.get("AGE_MANIFEST", "out/age-phase0/subjects.csv"))
    return from_rows(rows, transform_fn, eval_transform_fn or mobileage_eval)
