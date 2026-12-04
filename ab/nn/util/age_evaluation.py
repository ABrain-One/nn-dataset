"""Score one complete manifest split from predictions keyed by relative image path."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from ab.nn.util.age_manifest import SPLITS, audit, read_csv, write_csv


def predict_split(model, dataset, device, batch_size=32):
    """Collect path-keyed predictions from one ordered agemanifest validation/test view."""
    import torch
    from torch.utils.data import DataLoader

    predictions = []
    model.eval()
    with torch.inference_mode():
        for images, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            output = model(images.to(device))
            if tuple(output.shape) not in ((len(images),), (len(images), 1)):
                raise ValueError("Expected one predicted age per image")
            start = len(predictions)
            for i, value in enumerate(output.flatten().tolist(), start=start):
                predictions.append({"path": dataset.rows[i]["path"], "predicted_years": value})
    return predictions


def summarize(errors, tolerances):
    if not errors:
        return {"n": 0}
    return {"n": len(errors), "mae_years": statistics.mean(errors),
            "median_absolute_error_years": statistics.median(errors),
            "rmse_years": math.sqrt(statistics.mean(e * e for e in errors)),
            "fraction_within_years": {f"{t:g}": sum(e <= t for e in errors) / len(errors)
                                      for t in tolerances}}


def evaluate(rows, split, predictions, tolerances=(1, 3, 5), edges=(13, 20, 35, 50, 65)):
    """Use true age for left-inclusive groups. Reject missing, repeated and extra predictions."""
    coverage = audit(rows)
    if split not in SPLITS or split not in coverage["images_per_split"]:
        raise ValueError(f"Empty or unknown split: {split}")
    if not tolerances or any(not math.isfinite(t) or t < 0 for t in tolerances):
        raise ValueError("Expected non-negative finite year tolerances")
    if list(edges) != sorted(set(edges)) or any(not math.isfinite(e) or e <= 0 for e in edges):
        raise ValueError("Group boundaries must be positive, finite and increasing")
    by_path = {}
    for row in predictions:
        value = float(row["predicted_years"])
        if row["path"] in by_path or not math.isfinite(value):
            raise ValueError(f"Duplicate or non-finite prediction for {row['path']}")
        by_path[row["path"]] = value
    expected = [r for r in rows if r["split"] == split]
    if by_path.keys() != {r["path"] for r in expected}:
        raise ValueError("Prediction paths must exactly match the requested split")

    groups = [[] for _ in range(len(edges) + 1)]
    details = []
    for row in expected:
        actual = float(row["age_years"])
        prediction = by_path[row["path"]]
        error = abs(prediction - actual)
        groups[sum(actual >= edge for edge in edges)].append(error)
        details.append({"path": row["path"], "subject_id": row.get("subject_id", ""),
                        "split": split, "age_years": actual, "predicted_years": prediction,
                        "absolute_error_years": error})
    report = summarize([r["absolute_error_years"] for r in details], tolerances)
    report["split"] = split
    report["manifest_audit"] = coverage
    report["age_groups"] = [
        {"from_years_inclusive": low, "to_years_exclusive": high, **summarize(errors, tolerances)}
        for low, high, errors in zip([0, *edges], [*edges, None], groups)]
    return details, report


def export(output, details, report):
    # A new directory keeps each run and its two artifacts together.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "predictions.csv", details[0].keys(), details)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--tolerances", type=float, nargs="+", default=[1, 3, 5])
    parser.add_argument("--edges", type=float, nargs="+", default=[13, 20, 35, 50, 65])
    args = parser.parse_args()
    details, report = evaluate(read_csv(args.manifest), args.split, read_csv(args.predictions),
                               args.tolerances, args.edges)
    report["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    export(args.output, details, report)


if __name__ == "__main__":
    main()
