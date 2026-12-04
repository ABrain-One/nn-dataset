import json
import os
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from ab.nn.util import agedb_prepare, mobileage_agedb
from ab.nn.util.age_evaluation import export
from ab.nn.util.age_manifest import FIELDS, read_csv, write_csv
from ab.nn.util.agedb_integrity import inspect_images
from ab.nn.util.mobileage_agedb import FROZEN_SHA, score, verify_audit


class MobileAgeEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        directory = self.root / "AgeDB"
        directory.mkdir()
        self.rows = []
        rng = np.random.default_rng(42)
        for i, (age, split) in enumerate([(30, "train"), (41, "val"), (18, "test"), (98, "test")]):
            path = f"AgeDB/{i}_Fixture{i}_{age}_f.jpg"
            pixels = rng.integers(0, 256, (41, 57, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(self.root / path)
            self.rows.append(dict(path=path, subject_id=f"Fixture{i}", age_years=str(age), split=split))

    def test_pixel_audit_binding(self):
        with self.assertRaisesRegex(ValueError, "pixel audit"):
            verify_audit(self.rows, self.root, {"status": "ok", "command": "inspect"})
        report = {"status": "ok", "command": "audit", "manifest_sha256": FROZEN_SHA}
        inspect_images(self.root / "AgeDB", self.rows, report)
        verify_audit(self.rows, self.root, report)
        (self.root / self.rows[-1]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            verify_audit(self.rows, self.root, report)

    @unittest.skipUnless(os.environ.get("TEST_MOBILEAGE_ONNX"), "requires archived B2.1 Git blob")
    def test_audit_to_prediction_files(self):
        manifest = self.root / "fixture.csv"
        write_csv(manifest, FIELDS, self.rows)
        manifest_sha = agedb_prepare.digest(manifest.read_bytes())
        audit_file = self.root / "audit.json"
        permissions = "Generated JPEG fixtures"
        review = "All four generated images reviewed"
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        output = Path("out/evaluation")
        args = ["--manifest", str(manifest), "--image-root", str(self.root)]
        # Only the test process accepts this generated manifest as its frozen split.
        with patch.object(agedb_prepare, "FROZEN_SHA", manifest_sha), patch.object(
                mobileage_agedb, "FROZEN_SHA", manifest_sha):
            agedb_prepare.main(["audit", *args, "--report", str(audit_file), "--provenance", permissions])
            mobileage_agedb.main([*args, "--audit", str(audit_file), "--review", review, "--output", str(output)])

        rows = read_csv(output / "predictions.csv")
        report = json.loads((output / "summary.json").read_text())
        self.assertEqual([r["path"] for r in rows], [r["path"] for r in self.rows[2:]])
        ages = [float(r["age_years"]) for r in self.rows[2:]]
        errors = [abs(float(r["predicted_years"]) - age) for r, age in zip(rows, ages)]
        self.assertEqual([float(r["absolute_error_years"]) for r in rows], errors)
        self.assertAlmostEqual(report["mae_years"], sum(errors) / len(errors))
        self.assertAlmostEqual(report["rmse_years"], (sum(e**2 for e in errors) / len(errors))**0.5)
        self.assertEqual(report["median_absolute_error_years"], statistics.median(errors))
        self.assertEqual([g["n"] for g in report["age_groups"]], [0, 1, 0, 0, 0, 1])
        self.assertEqual(report["age_65_and_over"]["mae_years"], errors[1])
        times = [float(r["forward_ms"]) for r in rows]
        self.assertTrue(all(t > 0 for t in times))
        self.assertEqual(report["forward_ms"]["median"], statistics.median(times))
        self.assertEqual(report["manifest_sha256"], manifest_sha)
        self.assertEqual(report["audit_sha256"], agedb_prepare.digest(audit_file.read_bytes()))
        self.assertEqual(report["checkpoint_sha256"], mobileage_agedb.ONNX_SHA)
        self.assertEqual(report["source_permissions"], permissions)
        self.assertEqual(report["review"], review)

    @unittest.skipUnless(os.environ.get("TEST_MOBILEAGE_ONNX"), "requires archived B2.1 Git blob")
    def test_frozen_onnx_inference_and_export(self):
        details, report = score(self.rows, self.root)
        repeat, _ = score(self.rows, self.root)
        values = [d["predicted_years"] for d in details]
        self.assertEqual(values, [d["predicted_years"] for d in repeat])
        self.assertEqual([d["path"] for d in details], [r["path"] for r in self.rows[2:]])
        self.assertAlmostEqual(report["mae_years"], (abs(values[0]-18) + abs(values[1]-98)) / 2)
        self.assertEqual(report["age_above_output_range"]["n"], 1)
        self.assertLessEqual(report["age_above_output_range"]["mean_signed_error_years"], -3)
        self.assertGreater(report["forward_ms"]["median"], 0)
        out = self.root / "run"
        export(out, details, report)
        self.assertEqual(json.loads((out / "summary.json").read_text())["n"], 2)
        with self.assertRaises(FileExistsError):
            export(out, details, report)
