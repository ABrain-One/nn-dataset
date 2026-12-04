"""Evaluate the frozen B2.1 MobileAgeNet ONNX on the reviewed AgeDB test partition."""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import PIL
import torch
import torchvision

from ab.nn.loader.agedb import mobileage_eval
from ab.nn.loader.agemanifest import AgeImages, NORM
from ab.nn.util.age_evaluation import evaluate, export, predict_split, summarize
from ab.nn.util.agedb_integrity import IMAGE_EXTENSIONS
from ab.nn.util.agedb_prepare import FROZEN_SHA, canonical_dir, digest, frozen_rows, same_members


ONNX_BLOB = "06e54b68d99c6209ec6a7d21d7bb9e0f51aa006d"
ONNX_SHA = "efc23bce25533e028c88f9dbb90ba76060f3892ae631e7f5dfcbb8746bdb0a08"


class FrozenMobileAgeNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        repo = Path(__file__).resolve().parents[3]
        data = subprocess.check_output(["git", "cat-file", "blob", ONNX_BLOB], cwd=repo)
        if digest(data) != ONNX_SHA:
            raise ValueError("MobileAgeNet ONNX digest differs from the B2.1 export")
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        # OpenCV DNN defaults to CPU. The 5.x OpenCV engine exposes CPU only.
        self.elapsed_ms = []

    def forward(self, image):
        if image.shape != (1, 3, 224, 224) or image.dtype != torch.float32:
            raise ValueError("Expected one float32 NCHW image")
        array = image.contiguous().numpy()
        start = time.perf_counter_ns()
        self.net.setInput(array)
        result = self.net.forward()
        self.elapsed_ms.append((time.perf_counter_ns() - start) / 1e6)
        return torch.from_numpy(result.copy())


def verify_audit(rows, root, audit_data):
    if (audit_data.get("status") != "ok" or audit_data.get("command") not in {"audit", "local", "download"}
            or audit_data.get("manifest_sha256") != FROZEN_SHA or audit_data.get("images_decoded") != len(rows)
            or any(audit_data[k] for k in ("invalid_images", "missing_images", "unexpected_images"))):
        raise ValueError("A successful full pixel audit of this frozen manifest is required")
    directory = canonical_dir(root)
    expected = {r["path"] for r in rows}
    present = {p.relative_to(root).as_posix() for p in directory.rglob("*")
               if p.suffix.lower() in IMAGE_EXTENSIONS}
    same_members(expected, present, "Current images versus reviewed audit")
    inventory = hashlib.sha256()
    for path in sorted(expected):
        image = root / path
        if image.resolve() != image.absolute() or not image.is_file():
            raise ValueError(f"Image is missing or redirected: {path}")
        inventory.update(json.dumps([path, digest(image.read_bytes())], ensure_ascii=True).encode() + b"\n")
    if inventory.hexdigest() != audit_data["image_inventory_sha256"]:
        raise ValueError("JPEG inventory differs from the reviewed audit")


def score(rows, root):
    test = AgeImages([row for row in rows if row["split"] == "test"], root, mobileage_eval(NORM))
    model = FrozenMobileAgeNet().eval()
    # Fix CPU concurrency for this run and restore caller settings on exit.
    cv_threads, torch_threads = cv2.getNumThreads(), torch.get_num_threads()
    try:
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        warm = torch.zeros(1, 3, 224, 224)
        with torch.inference_mode():
            first = model(warm)
            if not torch.equal(first, model(warm)) or not torch.isfinite(first).all():
                raise RuntimeError("Frozen model failed deterministic warm-up")
        model.elapsed_ms.clear()
        start = time.perf_counter()
        predictions = predict_split(model, test, "cpu", batch_size=1)
        wall_seconds = time.perf_counter() - start
    finally:
        cv2.setNumThreads(cv_threads)
        torch.set_num_threads(torch_threads)
    details, report = evaluate(rows, "test", predictions)
    if any(not 1 <= d["predicted_years"] <= 95 for d in details):
        raise ValueError("Unexpected output outside frozen model bounds")
    for d, ms in zip(details, model.elapsed_ms):
        d["forward_ms"] = ms
    for name, minimum in (("age_65_and_over", 65), ("age_above_output_range", 96)):
        subset = [d for d in details if d["age_years"] >= minimum]
        report[name] = summarize([d["absolute_error_years"] for d in subset], (1, 3, 5))
        if subset:
            report[name]["mean_signed_error_years"] = statistics.mean(
                d["predicted_years"] - d["age_years"] for d in subset)
    report.update(checkpoint_sha256=ONNX_SHA, checkpoint_git_blob=ONNX_BLOB, output_range_years=[1, 95],
                  test_age_range_years=[min(d["age_years"] for d in details), max(d["age_years"] for d in details)],
                  preprocessing="PIL RGB, direct bicubic 224x224, float32 /255, ImageNet normalize, NCHW",
                  normalization_mean=NORM[0], normalization_std=NORM[1], batch_size=1,
                  backend="OpenCV DNN CPU", opencv_threads=1, torch_threads=1, zero_warmups=2,
                  platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                  opencv=cv2.__version__, numpy=np.__version__, pillow=PIL.__version__,
                  torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  scoring_wall_seconds=wall_seconds, forward_ms={
                      "scope": "setInput + synchronous forward, excludes image IO and preprocessing",
                      "mean": statistics.mean(model.elapsed_ms), "median": statistics.median(model.elapsed_ms),
                      "p95": float(np.percentile(model.elapsed_ms, 95))})
    return details, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("out/age-phase0/subjects.csv"))
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--review", required=True, help="Record the disposition of the audit findings")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.review.strip():
        parser.error("Record the outcome of the pixel audit review")
    if args.output.exists() or not args.output.resolve().is_relative_to(Path("out").resolve()):
        parser.error("Choose a fresh output directory under out/")
    rows = frozen_rows(args.manifest)
    audit_bytes = args.audit.read_bytes()
    audit_data = json.loads(audit_bytes)
    root = args.image_root.resolve()
    verify_audit(rows, root, audit_data)
    details, report = score(rows, root)
    report.update(dataset="AgeDB", target="chronological age", manifest_sha256=FROZEN_SHA,
                  audit_sha256=digest(audit_bytes), image_inventory_sha256=audit_data["image_inventory_sha256"],
                  source=audit_data["source"], source_revision=audit_data["source_revision"],
                  metadata_sha256=audit_data["metadata_sha256"], source_permissions=audit_data["permissions"],
                  review=args.review.strip())
    export(args.output, details, report)
    print(f"{report['n']} test images, MAE {report['mae_years']:.6f} years; outputs in {args.output}")


if __name__ == "__main__":
    main()
