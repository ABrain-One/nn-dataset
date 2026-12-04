"""Private whole-release audit for canonical AgeDB JPEGs."""
import hashlib
import io
import itertools
import json
import unicodedata
from collections import Counter, defaultdict
from difflib import get_close_matches

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def alias_candidates(rows):
    names = sorted({row["subject_id"] for row in rows})
    normalized = defaultdict(list)
    for name in names:
        key = "".join(c for c in unicodedata.normalize("NFKD", name).casefold() if c.isalnum())
        normalized[key].append(name)
    pairs = []
    keys = sorted(normalized)
    for i, key in enumerate(keys):
        pairs.extend(itertools.combinations(normalized[key], 2))
        for other in get_close_matches(key, keys[i+1:], n=len(keys), cutoff=0.90):
            pairs.extend(itertools.product(normalized[key], normalized[other]))
    return pairs


def near_candidates(groups):
    """Retrieve every pair of 64-bit dHashes with Hamming distance <= 2.

    Three disjoint bands ensure such hashes share at least one band exactly.
    Keep filenames grouped by hash so identical thumbnails take linear space.
    """
    pairs = []
    indexes = [defaultdict(list) for _ in range(3)]
    for value in sorted(groups):
        neighbors = set()
        for index, shift, mask in zip(indexes, (0, 22, 43), (0x3fffff, 0x1fffff, 0x1fffff)):
            bucket = index[(value >> shift) & mask]
            neighbors.update(bucket)
            bucket.append(value)
        if len(groups[value]) > 1:
            pairs.append((value, value))
        pairs.extend((other, value) for other in sorted(neighbors) if (other ^ value).bit_count() <= 2)
    return pairs


def inspect_images(directory, rows, report):
    by_path = {row["path"]: row["split"] for row in rows}
    actual = {f"AgeDB/{p.relative_to(directory).as_posix()}" for p in directory.rglob("*")
              if p.suffix.lower() in IMAGE_EXTENSIONS}
    report["missing_images"] = sorted(by_path.keys() - actual)
    report["unexpected_images"] = sorted(actual - by_path.keys())
    byte_groups, pixel_groups, thumbnails = defaultdict(list), defaultdict(list), defaultdict(list)
    dimensions, formats = Counter(), Counter()
    invalid = {}
    inventory = hashlib.sha256()
    for path in sorted(by_path.keys() & actual):
        image_path = directory / path.split("/", 1)[1]
        try:
            if image_path.resolve() != image_path.absolute() or not image_path.is_file():
                raise ValueError("Non-regular or redirected image")
            data = image_path.read_bytes()
            byte_hash = hashlib.sha256(data).hexdigest()
            with Image.open(io.BytesIO(data)) as image:
                formats[str(image.format)] += 1
                if image.format != "JPEG":
                    raise ValueError(f"Expected JPEG, found {image.format}")
                rgb = image.convert("RGB")
                rgb.load()
            size = f"{rgb.width}x{rgb.height}"
            dimensions[size] += 1
            pixel_hash = hashlib.sha256(size.encode() + b"\0" + rgb.tobytes()).hexdigest()
            thumb = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
            dhash = 0
            for y in range(8):
                for x in range(8):
                    i = 9 * y + x
                    dhash = (dhash << 1) | (thumb[i] > thumb[i+1])
            byte_groups[byte_hash].append(path)
            pixel_groups[pixel_hash].append(path)
            thumbnails[dhash].append(path)
            inventory.update(json.dumps([path, byte_hash], ensure_ascii=True).encode() + b"\n")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            invalid[path] = str(exc)

    def spans_splits(paths):
        return len({by_path[p] for p in paths}) > 1

    report.update(images_decoded=sum(dimensions.values()), invalid_images=invalid,
                  image_dimensions=dict(dimensions), image_formats=dict(formats),
                  image_inventory_sha256=inventory.hexdigest())
    for key, groups in (("byte", byte_groups), ("rgb_pixel", pixel_groups)):
        duplicates = [paths for paths in groups.values() if len(paths) > 1]
        report[key + "_duplicates"] = duplicates
        report[key + "_cross_split_groups"] = sum(spans_splits(paths) for paths in duplicates)
    pairs = near_candidates(thumbnails)
    report["near_duplicate_review"] = {
        "method": "64-bit horizontal dHash, Hamming distance <= 2, candidates only",
        "groups": {f"{v:016x}": thumbnails[v] for v in sorted({v for pair in pairs for v in pair})},
        "hash_pairs": [[f"{a:016x}", f"{b:016x}"] for a, b in pairs],
        "cross_split_hash_pairs": sum(spans_splits(thumbnails[a] + thumbnails[b]) for a, b in pairs),
    }
    if invalid or report["unexpected_images"] or report["missing_images"]:
        raise ValueError(f"Image audit failed: {len(invalid)} invalid, "
                         f"{len(report['missing_images'])} missing, {len(report['unexpected_images'])} unexpected")
