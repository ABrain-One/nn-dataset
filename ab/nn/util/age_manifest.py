"""Create and audit single-dataset age manifests. Paths use relative POSIX syntax."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath

FIELDS = ("path", "age_years", "subject_id", "split")
SPLITS = ("train", "val", "test")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(rows, *, assigned=True):
    if not rows:
        raise ValueError("Empty manifest")
    seen = set()
    identities = defaultdict(set)
    missing = 0
    counts = Counter()
    for row in rows:
        name = row["path"]
        path = PurePosixPath(name)
        if (not path.parts or name != path.as_posix() or "\\" in name
                or PureWindowsPath(name).drive or path.is_absolute() or ".." in path.parts):
            raise ValueError(f"Expected a canonical relative image path: {name!r}")
        if name.casefold() in seen:
            raise ValueError(f"Duplicate image path: {name}")
        seen.add(name.casefold())
        age = float(row["age_years"])
        if not math.isfinite(age) or age < 0:
            raise ValueError(f"Invalid age for {name}")
        split = row.get("split", "")
        if assigned and split not in SPLITS:
            raise ValueError(f"Invalid split for {name}: {split!r}")
        counts[split] += 1
        subject = row.get("subject_id", "").strip()
        if subject:
            identities[subject].add(split)
        else:
            missing += 1
    return {"images": len(rows), "images_per_split": dict(counts),
            "known_subjects": len(identities), "images_without_subject_id": missing,
            "known_subjects_per_split": {s: sum(s in parts for parts in identities.values()) for s in counts},
            "known_subjects_crossing_splits": sum(len(parts) > 1 for parts in identities.values())}


def make_manifest(rows, seed=42):
    """70/10/20 by number of groups. At least one group goes to each partition."""
    stats = audit(rows, assigned=False)
    if any(row.get("split") for row in rows):
        raise ValueError("Input already has split assignments. Use audit for an official fold.")
    if 0 < stats["images_without_subject_id"] < len(rows):
        raise ValueError("Resolve partial identity metadata before constructing new splits")
    use_subjects = bool(stats["known_subjects"])
    def group(row):
        return row["subject_id"].strip() if use_subjects else row["path"]

    def sort_key(key):
        return hashlib.sha256(f"{seed}\0{key}".encode()).digest(), key

    groups = sorted({group(row) for row in rows}, key=sort_key)
    if len(groups) < 3:
        raise ValueError("Need at least three distinct groups")
    train_end = min(len(groups) - 2, max(1, round(0.7 * len(groups))))
    val_end = min(len(groups) - 1, train_end + max(1, round(0.1 * len(groups))))
    assignments = dict.fromkeys(groups[:train_end], "train")
    assignments.update(dict.fromkeys(groups[train_end:val_end], "val"))
    assignments.update(dict.fromkeys(groups[val_end:], "test"))
    return [{"path": r["path"], "age_years": r["age_years"],
             "subject_id": r.get("subject_id", "").strip(), "split": assignments[group(r)]}
            for r in sorted(rows, key=lambda r: r["path"])]


def agedb_dir_rows(records):
    """Decode the DIR release's imageNumber_person_age_gender filename convention."""
    rows = []
    for record in records:
        number, person_age_gender = PurePosixPath(record["path"]).stem.split("_", 1)
        person, age, _ = person_age_gender.rsplit("_", 2)
        if not number.isdigit() or not person or float(record["age"]) != float(age):
            raise ValueError(f"AgeDB filename or annotation mismatch: {record['path']}")
        rows.append(dict(path=record["path"], subject_id=person, age_years=record["age"],
                         split=record["split"]))
    audit(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("split")
    create.add_argument("metadata", type=Path)
    create.add_argument("manifest", type=Path)
    create.add_argument("--seed", type=int, default=42)
    check = commands.add_parser("audit")
    check.add_argument("manifest", type=Path)
    agedb = commands.add_parser("agedb-dir", help="Import the published DIR CSV and named identities")
    agedb.add_argument("metadata", type=Path)
    agedb.add_argument("manifest", type=Path)
    agedb.add_argument("--new-subject-split", action="store_true")
    agedb.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "split":
        rows = make_manifest(read_csv(args.metadata), args.seed)
        write_csv(args.manifest, FIELDS, rows)
    elif args.command == "agedb-dir":
        rows = agedb_dir_rows(read_csv(args.metadata))
        if args.new_subject_split:
            rows = make_manifest([dict(r, split="") for r in rows], args.seed)
        write_csv(args.manifest, FIELDS, rows)
    else:
        rows = read_csv(args.manifest)
    result = audit(rows)
    result["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if args.command == "split" or getattr(args, "new_subject_split", False):
        result["seed"] = args.seed
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
