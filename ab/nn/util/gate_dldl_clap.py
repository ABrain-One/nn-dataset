"""Evaluate GATE-s on DLDL-v2's aligned ChaLearn15 images with MWR labels."""
import argparse
import csv
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ab.nn.util.gate_clap import file_hash, run


ARCHIVE_SHA256 = "08fb9e4f6318138f882e6f98d4addec98f1572bed71c994443c6890059bc1fb9"
CHECKPOINT_SHA256 = "dd7f0ab5905db28bc4951435dc08eaf17d871d997835f2970a75a89d5883e822"
FOLDERS = {"train": "Train", "val": "Valid", "test": "Test"}


def prepare(archive, annotations, root):
    if file_hash(archive) != ARCHIVE_SHA256:
        raise ValueError("Expected the DLDL-v2 Align-ChaLearn15 archive recorded in the report")
    with annotations.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if Counter(row["database"] for row in rows) != {"train": 2476, "val": 1136, "test": 1079}:
        raise ValueError("Unexpected annotation split counts")
    filenames = {row["filename"] for row in rows}
    if len(filenames) != len(rows) or any(not re.fullmatch(r"image_[0-9]+\.jpg", f) for f in filenames):
        raise ValueError("Expected distinct MWR image filenames")
    expected = {f"Align.5/{FOLDERS[r['database']]}/{r['filename']}" for r in rows}
    seen = set()
    hashes = defaultdict(list)
    for folder in FOLDERS.values():
        (root / "Align.5" / folder).mkdir(parents=True)
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if member.isdir():
                continue
            if member.name not in expected or member.name in seen or not member.isfile():
                raise ValueError(f"Unexpected archive member {member.name}")
            data = source.extractfile(member).read()
            (root / member.name).write_bytes(data)
            hashes[hashlib.sha256(data).digest()].append(member.name)
            seen.add(member.name)
    if expected != seen:
        raise ValueError(f"Missing {len(expected - seen)} annotated images")
    for name, is_test in (("reference.txt", False), ("test.txt", True)):
        with (root / name).open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("filename age stdv directory\n")
            for row in rows:
                if (row["database"] == "test") == is_test:
                    stream.write(f"{row['filename']} {row['age']} {row['stdv']} {FOLDERS[row['database']]}\n")
    duplicates = [names for names in hashes.values() if len(names) > 1]
    return {
        "protocol": "GATE-s CLAP2015 checkpoint on DLDL-v2 aligned crops and MWR labels",
        "gate_original_crop_and_list_equivalence": "unverified",
        "archive_sha256": ARCHIVE_SHA256, "annotations_csv_sha256": file_hash(annotations),
        "matched_per_split": dict(Counter(r["database"] for r in rows)),
        "byte_identical_image_groups": duplicates,
        "subject_ids": "unavailable",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "annotations", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", default=16, type=int)
    args = parser.parse_args()
    if file_hash(args.checkpoint) != CHECKPOINT_SHA256:
        parser.error("Expected the released GATE-s CLAP checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("Choose a new output directory")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp)
        provenance = prepare(args.archive, args.annotations, root)
        print(json.dumps(provenance), flush=True)
        report = run(SimpleNamespace(**vars(args), trainval=root / "reference.txt", test=root / "test.txt",
                                     image_root=root / "Align.5", smoke=False), provenance=provenance)
        print(f"Scored {report['n']} test images. MAE {report['mae_years']:.6f} apparent-age years.")


if __name__ == "__main__":
    main()
