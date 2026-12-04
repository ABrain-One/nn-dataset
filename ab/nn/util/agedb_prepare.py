"""Prepare immutable AgeDB inputs. Only the download subcommand retrieves images."""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import tempfile
from pathlib import Path

import PIL

from ab.nn.util.age_manifest import audit
from ab.nn.util.agedb_integrity import IMAGE_EXTENSIONS, alias_candidates, inspect_images

REPO = "marcelohaps/agedb"
METADATA = "train/metadata.csv"
FROZEN_SHA = "ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb"
COLUMNS = set("file_name label label_name identity image_id age age_decade age_group gender gender_label source_filename".split())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def frozen_rows(path):
    data = Path(path).read_bytes()
    if digest(data) != FROZEN_SHA:
        raise ValueError(f"Frozen manifest SHA-256 mismatch: {digest(data)}")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    coverage = audit(rows)
    if coverage["images_without_subject_id"] or coverage["known_subjects_crossing_splits"]:
        raise ValueError("Frozen manifest has missing or overlapping identity labels")
    for row in rows:
        filename = row["path"].removeprefix("AgeDB/")
        _, person, age, _ = parse_name(filename)
        if (row["path"] != "AgeDB/" + filename or person != row["subject_id"]
                or age != float(row["age_years"])):
            raise ValueError(f"Manifest disagrees with original filename: {filename!r}")
    return rows


def parse_name(name):
    # A single portable filename. Do not normalize distinct Unicode identity strings.
    if not name or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        raise ValueError(f"Unsafe source filename: {name!r}")
    match = re.fullmatch(r"([0-9]+)_(.+)_([0-9]+)_([mf])\.jpg", name)
    if not match:
        raise ValueError(f"Invalid original filename: {name!r}")
    number, person, age, gender = match.groups()
    # Phase 0 stripped outer whitespace from person IDs when freezing the split.
    # Keep the entire filename byte-for-byte, including internal spaces before "_".
    return int(number), person.strip(), int(age), gender


def same_members(expected, actual, context):
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise ValueError(f"{context}: {len(missing)} missing, {len(extra)} unexpected; "
                         f"examples missing={sorted(missing)[:3]!r}, unexpected={sorted(extra)[:3]!r}")


def reconcile(metadata, rows):
    expected = {r["path"].split("/")[1]: r for r in rows}
    paths, names, ids = {}, set(), set()
    classes, identities = {}, {}
    with Path(metadata).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not COLUMNS.issubset(reader.fieldnames or ()) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or repeated mirror metadata columns")
        for record in reader:
            name = record["source_filename"]
            number, person, age, gender = parse_name(name)
            path = record["file_name"] or ""
            if not re.fullmatch(r"images/[a-zA-Z0-9_-]+/" + re.escape(name), path):
                raise ValueError(f"Invalid shard path for {name!r}: {path!r}")
            if name.casefold() in names or number in ids:
                raise ValueError(f"Duplicate filename or image ID: {name!r}")
            names.add(name.casefold())
            ids.add(number)
            if (record["identity"] != person or record["label_name"] != person
                    or int(record["image_id"]) != number or int(record["age"]) != age
                    or record["gender"] != gender
                    or record["gender_label"] != {"m": "male", "f": "female"}[gender]):
                raise ValueError(f"Filename-derived annotations disagree at CSV line {reader.line_num}: {name!r}")
            label = int(record["label"])
            if classes.setdefault(label, person) != person or identities.setdefault(person, label) != label:
                raise ValueError(f"Inconsistent identity class index at line {reader.line_num}")
            if name in expected:
                row = expected[name]
                if row["subject_id"] != person or float(row["age_years"]) != age:
                    raise ValueError(f"Mirror and manifest disagree: {name!r}")
            paths[name] = "train/" + path
    same_members(set(expected), set(paths), "Mirror versus frozen manifest")
    return paths


def mirror_index(args, rows, report):
    import huggingface_hub
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    sha = api.dataset_info(REPO, revision=args.revision).sha
    if not re.fullmatch(r"[a-f0-9]{40}", sha or ""):
        raise ValueError(f"Hub did not resolve a full commit SHA: {sha!r}")
    kwargs = dict(repo_id=REPO, repo_type="dataset", revision=sha, cache_dir=args.cache)
    if re.fullmatch(r"[a-f0-9]{40}", args.revision) and args.revision != sha:
        raise ValueError("Hub resolved a different commit than requested")
    report.update(source=REPO, source_revision=sha, mirror_license="other",
                  huggingface_hub=getattr(huggingface_hub, "__version__", None))
    metadata = Path(hf_hub_download(filename=METADATA, **kwargs))
    report["metadata_sha256"] = digest(metadata.read_bytes())
    paths = reconcile(metadata, rows)
    report["matched_metadata_records"] = len(paths)
    listed = {entry for entry in api.list_repo_files(REPO, repo_type="dataset", revision=sha)
              if entry.startswith("train/images/") and Path(entry).suffix.lower() in IMAGE_EXTENSIONS}
    same_members(set(paths.values()), listed, "Pinned image tree versus metadata")
    report["matched_remote_image_paths"] = len(listed)
    return paths, kwargs


def local_index(directory):
    directory = Path(directory).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("Local source must be an extracted directory")
    sources = {}
    folded = set()
    for path in directory.rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if not path.resolve(strict=True).is_relative_to(directory) or not path.is_file():
            raise ValueError(f"Image outside local source or not a file: {path}")
        name = path.name
        if name.casefold() in folded:
            raise ValueError(f"Duplicate or case-colliding local filename: {name!r}")
        folded.add(name.casefold())
        sources[name] = path
    return sources


def canonical_dir(root):
    root = Path(root).resolve()
    directory = root / "AgeDB"
    if directory.resolve() != directory:
        raise ValueError("Canonical AgeDB directory redirects to another location")
    return directory


def copy_image(source, target):
    if target.is_symlink() or target.resolve() != target.absolute():
        raise ValueError(f"Redirected destination: {target}")
    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"Existing JPEG differs: {target.name!r}")
        return
    # Stage in the same filesystem, then publish atomically without replacing a concurrent writer.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as staged:
        tmp = Path(staged.name)
    try:
        shutil.copyfile(source, tmp)
        try:
            if os.name == "nt":
                # Windows rename fails when the destination exists. POSIX rename replaces it.
                tmp.rename(target)
            else:
                os.link(tmp, target)
        except FileExistsError:
            if target.is_symlink() or target.read_bytes() != tmp.read_bytes():
                raise ValueError(f"Concurrent destination conflict: {target}")
    finally:
        tmp.unlink(missing_ok=True)


def execute(args, report):
    report.update(command=args.command, manifest_sha256=digest(args.manifest.read_bytes()),
                  permissions=getattr(args, "provenance", "Metadata inspection only"), images_decoded=0,
                  python=platform.python_version(), pillow=PIL.__version__,
                  unresolved=["567 recorded identity strings versus 568 people in published descriptions",
                              "Name IDs cannot establish biological identity or cross-dataset independence"])
    rows = frozen_rows(args.manifest)
    report["manifest_audit"] = audit(rows)
    report["identity_review_candidates"] = alias_candidates(rows)
    genders = {}
    spaced_names = []
    for row in rows:
        person_field, _, gender = Path(row["path"]).stem.split("_", 1)[1].rsplit("_", 2)
        if person_field != person_field.strip():
            spaced_names.append(row["path"])
        genders.setdefault(row["subject_id"], set()).add(gender)
    report["paths_with_outer_identity_whitespace"] = spaced_names
    report["identity_gender_inconsistencies"] = sorted(person for person, values in genders.items()
                                                       if len(values) > 1)
    ages = [int(float(r["age_years"])) for r in rows]
    report["age_range_years"] = [min(ages), max(ages)]
    expected = {r["path"].split("/")[1] for r in rows}
    if args.command in ("inspect", "download"):
        paths, kwargs = mirror_index(args, rows, report)
        if args.command == "inspect":
            report["unresolved"].append("Image bytes, crop provenance and pixel integrity unverified")
            return
    directory = canonical_dir(args.image_root)
    if args.command == "local":
        report.update(source=str(args.source.resolve()), source_revision=None,
                      metadata_basis="Sorted original filenames, UTF-8, LF-terminated")
        sources = local_index(args.source)
        report["metadata_sha256"] = digest("".join(f"{n}\n" for n in sorted(sources)).encode("utf-8"))
        same_members(expected, set(sources), "Local release versus frozen manifest")
    if args.command == "audit":
        report.update(source=str(directory), source_revision=None, metadata_sha256=None)
        if args.preparation_report:
            prior = json.loads(args.preparation_report.read_text(encoding="utf-8"))
            if (prior.get("status") != "ok" or prior.get("command") not in {"local", "download"}
                    or prior.get("manifest_sha256") != FROZEN_SHA):
                raise ValueError("Invalid preparation report")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        existing = {p.name for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
        if existing - expected:
            raise ValueError(f"Unexpected destination images: {sorted(existing - expected)[:3]!r}")
        for name in sorted(expected):
            if args.command == "download":
                from huggingface_hub import hf_hub_download
                source = Path(hf_hub_download(filename=paths[name], **kwargs))
            else:
                source = sources[name]
            copy_image(source, directory / name)
    inspect_images(directory, rows, report)
    if args.command == "audit" and args.preparation_report:
        if prior["image_inventory_sha256"] != report["image_inventory_sha256"]:
            raise ValueError("JPEG inventory changed since preparation")
        for key in ("source", "source_revision", "metadata_sha256", "permissions"):
            report[key] = prior[key]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for mode in ("inspect", "local", "download", "audit"):
        sub = modes.add_parser(mode)
        sub.add_argument("--manifest", type=Path, default=Path("out/age-phase0/subjects.csv"))
        sub.add_argument("--report", type=Path, required=True, help="New private JSON output path")
        if mode in ("inspect", "download"):
            sub.add_argument("--revision", required=mode == "download", default="main")
            sub.add_argument("--cache", type=Path, default=Path("out/agedb-hf/cache"))
        if mode != "inspect":
            sub.add_argument("--image-root", type=Path, required=True)
            sub.add_argument("--provenance", required=True, help="Release and source of research access")
        if mode == "local":
            sub.add_argument("--source", type=Path, required=True)
        if mode == "audit":
            sub.add_argument("--preparation-report", type=Path)
    args = parser.parse_args(argv)
    if args.command == "download" and not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("Use the full commit SHA from a successful inspect run")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    # Reserve the path first so a retry never overwrites earlier results.
    with args.report.open("x", encoding="utf-8") as output:
        try:
            execute(args, report)
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            raise
        else:
            report["status"] = "ok"
        finally:
            json.dump(report, output, ensure_ascii=True, indent=2)
            output.write("\n")
    print(f"{args.command} complete: {args.report}")


if __name__ == "__main__":
    main()
