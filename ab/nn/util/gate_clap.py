"""Evaluate the official GATE-s CLAP2015 checkpoint using its trainval and test lists."""
import argparse
import csv
import hashlib
import math
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import PIL
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset

from ab.nn.nn.GATES import Net
from ab.nn.transform.gate_eval import read_face, transform
from ab.nn.util.age_manifest import FIELDS, audit, write_csv
from ab.nn.util.age_evaluation import evaluate, export

REVISION = "3bc7bd4fc3b290446cb3c08e5cfccff8e399588b"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_list(path, split):
    """Match pandas.read_csv(sep=' ') with its inferred header and positional columns."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=" ")
        header = next(reader, [])
        if len(header) < 4:
            raise ValueError(f"Expected header and four space-separated columns in {path}")
        try:
            float(header[1])
        except ValueError:
            pass
        else:
            raise ValueError(f"Missing CLAP header in {path}. Check the authors' list format.")
        rows = []
        for fields in reader:
            if not fields:
                continue
            if len(fields) != len(header) or not fields[0] or not fields[3]:
                raise ValueError(f"Invalid CLAP row at {path}:{reader.line_num}")
            dispersion = float(fields[2])
            if not math.isfinite(dispersion) or dispersion < 0:
                raise ValueError(f"Invalid rater standard deviation at {path}:{reader.line_num}")
            rows.append(dict(path=f"{fields[3]}/{fields[0]}", age_years=fields[1],
                             apparent_age_std_years=dispersion,
                             subject_id="", split=split))
        if not rows:
            raise ValueError(f"No records in {path}")
        return rows


class Faces(Dataset):
    def __init__(self, rows, root):
        self.rows = rows
        self.root = Path(root)
        self.preprocess = transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.preprocess(read_face(self.root / self.rows[i]["path"]))


@torch.inference_mode()
def run(args, *, provenance=None):
    started = time.perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(999)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    reference = read_list(args.trainval, "train")
    queries = read_list(args.test, "test")
    if not args.smoke and (len(reference), len(queries)) != (3612, 1079):
        raise ValueError("Expected 3612 reference and 1079 query images for published CLAP2015")
    rows = reference + queries
    audit(rows)
    device = torch.device(args.device)
    model = Net((3, 224, 224), (1,), {"dataset": "clap"}, device)
    model.load_checkpoint(args.checkpoint)
    def batches(records):
        return DataLoader(Faces(records, args.image_root), batch_size=args.batch_size, shuffle=False)

    features = torch.cat([model.embed(x.to(device)).cpu() for x in batches(reference)])
    model.set_reference(features, torch.tensor([float(r["age_years"]) for r in reference]))
    predicted = torch.cat([model(x.to(device)).cpu() for x in batches(queries)]).flatten().tolist()
    details, report = evaluate(rows, "test", [dict(path=r["path"], predicted_years=p)
                                              for r, p in zip(queries, predicted)], (0, 1, 3, 5))
    for detail, row in zip(details, queries):
        detail["apparent_age_std_years"] = row["apparent_age_std_years"]
    # The published expression has no defined value for exact matches with zero dispersion.
    eps_errors = []
    for d in details:
        sigma = d["apparent_age_std_years"]
        error = d["absolute_error_years"]
        if sigma:
            eps_errors.append(-math.expm1(-0.5 * (error / sigma) ** 2))
        elif error:
            eps_errors.append(1.0)
    report["epsilon_error"] = sum(eps_errors) / len(details) if len(eps_errors) == len(details) else None
    report["undefined_epsilon_samples"] = len(details) - len(eps_errors)
    report.update({
        "dataset": "CLAP2015" if not args.smoke else "smoke fixture",
        "target": "apparent age", "fold": "eval_on_test" if not args.smoke else "smoke",
        "reference": "train+validation", "k": model.k,
        "source_revision": REVISION, "checkpoint_sha256": file_hash(args.checkpoint),
        "trainval_list_sha256": file_hash(args.trainval), "test_list_sha256": file_hash(args.test),
        "preprocessing": "OpenCV IMREAD_COLOR, RGB, linear resize 256 square, center crop 224, CLIP normalization",
        "seed": 999, "batch_size": args.batch_size, "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "platform": platform.platform(), "python": sys.version.split()[0], "torch": torch.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "torchvision": torchvision.__version__, "opencv": cv2.__version__, "pillow": PIL.__version__,
        "elapsed_seconds": time.perf_counter() - started,
    })
    if provenance:
        report["input_provenance"] = provenance
    export(args.output, details, report)
    write_csv(args.output / "manifest.csv", (*FIELDS, "apparent_age_std_years"), rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["checkpoint", "image-root", "trainval", "test", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--smoke", action="store_true", help="Label output as a smoke test and allow other counts")
    args = parser.parse_args()
    result = run(args)
    print(f"{result['dataset']} MAE: {result['mae_years']:.6f} years on {result['n']} images")


if __name__ == "__main__":
    main()
