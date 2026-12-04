import csv
import os
import tempfile
import unittest
from pathlib import Path

from ab.nn.util.gate_clap import read_list
from ab.nn.util.gate_dldl_clap import prepare


@unittest.skipUnless(os.getenv("DLDL_CLAP_ARCHIVE") and os.getenv("MWR_CLAP_CSV"),
                     "requires public DLDL images and MWR labels")
class PublicInputTests(unittest.TestCase):
    def test_all_images_match_original_annotation_order_and_labels(self):
        archive = Path(os.environ["DLDL_CLAP_ARCHIVE"])
        annotations = Path(os.environ["MWR_CLAP_CSV"])
        with annotations.open(encoding="utf-8", newline="") as stream:
            original = list(csv.DictReader(stream))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = prepare(archive, annotations, root)
            self.assertEqual(audit["matched_per_split"], {"train": 2476, "val": 1136, "test": 1079})
            self.assertEqual(audit["byte_identical_image_groups"], [])
            for filename, split in (("reference.txt", "train"), ("test.txt", "test")):
                actual = read_list(root / filename, split)
                expected = [r for r in original if (r["database"] == "test") == (split == "test")]
                self.assertEqual(len(actual), len(expected))
                for row, source in zip(actual, expected):
                    path = root / "Align.5" / row["path"]
                    self.assertTrue(path.is_file())
                    self.assertEqual(path.name, source["filename"])
                    self.assertEqual(float(row["age_years"]), float(source["age"]))
                    self.assertEqual(row["apparent_age_std_years"], float(source["stdv"]))
