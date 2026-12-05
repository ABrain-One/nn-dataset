import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torchvision import transforms as T

from ab.nn.util.Loader import load_dataset
from ab.nn.loader import utkface
from ab.nn.transform.Resize_ColorJit_Flip_Blur import transform as augmented
from ab.nn.util.age_evaluation import evaluate, export, predict_split
from ab.nn.util.age_manifest import FIELDS, agedb_dir_rows, audit, make_manifest, read_csv, write_csv


def catalog():
    return [dict(path=f"{i}-{j}.png", age_years=17 + j, subject_id=str(i))
            for i in range(15) for j in range(2)]


class AgeFoundationTests(unittest.TestCase):
    def test_reproducible_identity_splits(self):
        records = catalog()
        a = make_manifest(records)
        self.assertEqual(a, make_manifest(list(reversed(records))))
        self.assertNotEqual(a, make_manifest(records, seed=17))
        self.assertEqual(audit(a)["known_subjects_crossing_splits"], 0)
        self.assertEqual(set(audit(a)["images_per_split"]), {"train", "val", "test"})
        with self.assertRaises(ValueError):
            make_manifest(a)
        a[0]["split"] = "val" if a[1]["split"] != "val" else "test"
        self.assertGreater(audit(a)["known_subjects_crossing_splits"], 0)

    def test_missing_identity_and_invalid_metadata(self):
        data = catalog()
        data[0]["subject_id"] = ""
        with self.assertRaises(ValueError):
            make_manifest(data)
        for row in data:
            row["subject_id"] = ""
        self.assertEqual(audit(make_manifest(data))["images_without_subject_id"], 30)
        for bad in ("../a.png", "A:/a.png", data[0]["path"].upper()):
            with self.assertRaises(ValueError):
                make_manifest(data + [dict(data[0], path=bad)])
        with self.assertRaises(ValueError):
            make_manifest([dict(data[0], age_years="NaN")])

    def test_agedb_import_keeps_provider_membership(self):
        records = [{"age": "20", "path": "AgeDB/1_One_Person_20_f.jpg", "split": "train"},
                   {"age": "21", "path": "AgeDB/2_One_Person_21_f.jpg", "split": "test"}]
        rows = agedb_dir_rows(records)
        self.assertEqual(rows[0]["subject_id"], "One_Person")
        self.assertEqual(audit(rows)["known_subjects_crossing_splits"], 1)
        with self.assertRaises(ValueError):
            agedb_dir_rows([dict(records[0], age="22")])

    def test_utk_validation_and_heldout_ignore_training_augmentation(self):
        image = Image.linear_gradient("L").convert("RGB")
        items = [{"age": 20 + i % 4, "image": image} for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            "sys.modules", {"datasets": SimpleNamespace(load_dataset=lambda *a, **kw: items),
                            "ab.nn.util.Const": SimpleNamespace(data_dir=tmp)}
        ):
            _, _, train, test = utkface.loader(augmented, "age-regression")
            _, _, _, custom = utkface.loader(augmented, "age-regression",
                                             eval_transform_fn=lambda norm: T.ToTensor())
        val = test.val_set
        self.assertEqual(tuple(custom[0][0].shape), (3, image.height, image.width))
        self.assertEqual(tuple(test[0][0].shape), (3, 224, 224))
        self.assertIsNot(train.dataset, val.dataset)
        self.assertIs(train.dataset.dataset, val.dataset.dataset)
        self.assertIs(val.dataset, test.dataset)
        self.assertTrue(torch.equal(val[0][0], val[0][0]))
        self.assertTrue(torch.equal(test[0][0], test[0][0]))

    def test_known_metrics_and_keyed_export(self):
        rows = [dict(path=str(i), age_years=age, split="test")
                for i, age in enumerate([10, 20, 35, 65])]
        predictions = [dict(path=str(i), predicted_years=p)
                       for i, p in enumerate([10, 19, 38, 71])]
        details, m = evaluate(rows, "test", predictions[::-1], (1, 3, 5))
        self.assertEqual(m["mae_years"], 2.5)
        self.assertEqual(m["median_absolute_error_years"], 2)
        self.assertAlmostEqual(m["rmse_years"], math.sqrt(46 / 4))
        self.assertEqual(m["fraction_within_years"], {"1": .5, "3": .75, "5": .75})
        self.assertEqual([g["n"] for g in m["age_groups"]], [1, 0, 1, 1, 0, 1])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            export(output, details, m)
            self.assertEqual(read_csv(output / "predictions.csv")[-1]["absolute_error_years"], "6.0")
            self.assertTrue((output / "summary.json").is_file())
        for invalid in [predictions[1:], predictions + predictions[:1],
                        [dict(p, predicted_years="nan") for p in predictions]]:
            with self.assertRaises(ValueError):
                evaluate(rows, "test", invalid)

    def test_lemur_entry_point_and_deterministic_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.csv"
            rows = make_manifest(catalog())
            write_csv(path, FIELDS, rows)
            for r in rows:
                Image.linear_gradient("L").convert("RGB").save(root / r["path"])
            env = {"AGE_MANIFEST": str(path), "AGE_IMAGE_ROOT": tmp}
            transforms = Path(__file__).resolve().parents[1] / "ab/nn/transform"
            with patch.dict(os.environ, env):
                loaded = load_dataset("age-regression", "agemanifest", "Resize_ColorJit_Flip_Blur", transforms)
            shape, _, train, test = loaded
            val = loaded.val_set
            self.assertIs(val, test.val_set)
            self.assertIs(test, val.held_out_test)
            for name, dataset in (("train", train), ("val", val), ("test", test)):
                self.assertEqual([r["path"] for r in dataset.rows], [r["path"] for r in rows if r["split"] == name])
            self.assertEqual(shape, (1,))
            self.assertIsInstance(train.transform.transforms[1], T.RandomResizedCrop)
            for ds in [val, test]:
                img, label = ds[0]
                self.assertEqual(tuple(img.shape), (3, 224, 224))
                self.assertEqual(label.item(), float(ds.rows[0]["age_years"]))
                self.assertTrue(torch.equal(img, ds[0][0]))
            model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                        torch.nn.Linear(3, 1))
            predictions = predict_split(model, test, "cpu", batch_size=2)
            _, report = evaluate(rows, "test", predictions)
            self.assertEqual(report["n"], len(test))
