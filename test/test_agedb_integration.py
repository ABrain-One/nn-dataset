import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from ab.nn.loader.agemanifest import NORM
from ab.nn.util import agedb_prepare as prep
from ab.nn.util.Loader import load_dataset
from ab.nn.util.age_evaluation import evaluate, predict_split
from ab.nn.util.age_manifest import FIELDS, write_csv
from ab.nn.util.agedb_integrity import near_candidates


class AgeDBIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "official"
        self.source.mkdir()
        self.dest = self.root / "prepared"
        self.manifest = self.root / "manifest.csv"
        self.meta = self.root / "metadata.csv"
        self.sha = "a" * 40
        self.rows, self.records = [], []
        self.remote = {}
        rng = np.random.default_rng(42)
        for i, (subject, split, age) in enumerate([("One", "train", 99), ("Two", "val", 22),
                                                  ("Thrée", "test", 11)]):
            name = f"{i}_{subject}{' ' if i == 2 else ''}_{age}_f.jpg"
            path = "images/001/" + name
            self.rows.append(dict(path="AgeDB/" + name, subject_id=subject, age_years=str(age), split=split))
            self.records.append(dict(file_name=path, label=str(i+100), label_name=subject, identity=subject,
                                     image_id=str(i), age=str(age), age_decade=f"{age//10*10}s",
                                     age_group="example", gender_label="female", gender="f", source_filename=name))
            local = self.source / name
            Image.fromarray(rng.integers(0, 256, (25, 43, 3), dtype=np.uint8)).save(local)
            self.remote["train/" + path] = local
        write_csv(self.manifest, FIELDS, self.rows)
        self.frozen = prep.digest(self.manifest.read_bytes())
        frozen_patch = patch.object(prep, "FROZEN_SHA", self.frozen)
        frozen_patch.start()
        self.addCleanup(frozen_patch.stop)
        self.metadata(self.records)

    def metadata(self, records):
        with self.meta.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.records[0].keys())
            writer.writeheader()
            writer.writerows(records)

    def command(self, mode, report, *extra):
        args = [mode, "--manifest", self.manifest, "--report", self.root / report]
        if mode != "inspect":
            args += ["--image-root", self.dest, "--provenance", "synthetic fixture"]
        if mode == "local":
            args += ["--source", self.source]
        prep.main(list(map(str, [*args, *extra])))
        return json.loads((self.root / report).read_text())

    def hub(self):
        api = Mock()
        api.dataset_info.return_value.sha = self.sha
        api.list_repo_files.return_value = list(self.remote)
        files = {prep.METADATA: self.meta, **self.remote}
        def fetch(filename, repo_id, repo_type, revision, cache_dir):
            self.assertEqual((repo_id, repo_type, revision), (prep.REPO, "dataset", self.sha))
            cache = Path(cache_dir) / revision / filename
            cache.parent.mkdir(parents=True, exist_ok=True)
            if not cache.exists():
                cache.write_bytes(files[filename].read_bytes())
            return str(cache)
        hub = SimpleNamespace(HfApi=Mock(return_value=api), hf_hub_download=Mock(side_effect=fetch))
        return hub, api

    def test_pinned_inspection_download_and_cache_retry(self):
        hub, api = self.hub()
        cache = self.root / "cache"
        with patch.dict(sys.modules, huggingface_hub=hub):
            report = self.command("inspect", "inspect.json", "--cache", cache)
            self.assertEqual(report["matched_metadata_records"], 3)
            self.assertEqual(report["source_revision"], self.sha)
            api.dataset_info.assert_called_once_with(prep.REPO, revision="main")
            self.assertEqual(hub.hf_hub_download.call_count, 1)
            api.list_repo_files.assert_called_once_with(prep.REPO, repo_type="dataset", revision=self.sha)
            api.list_repo_files.reset_mock()
            self.assertFalse(self.dest.exists())
            opts = ["--cache", cache, "--revision", self.sha]
            first = self.command("download", "download.json", *opts)
            api.list_repo_files.assert_called_once_with(prep.REPO, repo_type="dataset", revision=self.sha)
            for record in self.records:
                name = record["source_filename"]
                self.assertEqual((self.dest/"AgeDB"/name).read_bytes(), (self.source/name).read_bytes())
                (self.source/name).unlink()  # A retry must be able to use the cached bytes.
            again = self.command("download", "again.json", *opts)
            self.assertEqual(again["image_inventory_sha256"], first["image_inventory_sha256"])
        self.assertEqual(self.frozen, prep.digest(self.manifest.read_bytes()))

    def test_reject_unsafe_paths_collisions_identity_class_and_bad_targets(self):
        r = self.records[0]
        for field, value in [("source_filename", "../escape.jpg"), ("file_name", "images/../"+r["source_filename"]),
                             ("file_name", "C:\\images\\"+r["source_filename"]), ("gender", "m"),
                             ("age", r["label"]), ("image_id", "18"), ("identity", "ONE"), ("label", "101")]:
            with self.subTest(field=field, value=value):
                self.metadata([dict(r, **{field:value}), *self.records[1:]])
                with self.assertRaises(ValueError):
                    prep.reconcile(self.meta, self.rows)
        for records in [self.records[:2], self.records + [r],
                        [*self.records, dict(r, source_filename=r["source_filename"].replace("One","ONE"),
                                             file_name=r["file_name"].replace("One","ONE"))]]:
            self.metadata(records)
            with self.assertRaises(ValueError):
                prep.reconcile(self.meta, self.rows)

    def test_mismatch_precedes_image_download(self):
        hub, api = self.hub()
        api.list_repo_files.return_value.append("train/images/002/extra.jpg")
        with patch.dict(sys.modules, huggingface_hub=hub):
            with self.assertRaisesRegex(ValueError, "unexpected"):
                self.command("download", "tree.json", "--cache", self.root/"cache", "--revision", self.sha)
            self.assertEqual(hub.hf_hub_download.call_count, 1)
            self.assertFalse(self.dest.exists())
            with self.assertRaises(SystemExit):
                self.command("download", "moving.json", "--revision", "main")
        self.manifest.write_bytes(self.manifest.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.command("local","changed.json")

    def test_local_import_loader_pixel_parity_split_and_scorer(self):
        with patch.dict(sys.modules, huggingface_hub=None):
            result = self.command("local", "local.json")
            again = self.command("audit", "audit.json", "--preparation-report", self.root/"local.json")
            self.assertEqual(result["images_decoded"], 3)
            self.assertEqual(again["image_inventory_sha256"], result["image_inventory_sha256"])
            with patch.dict(os.environ, AGE_IMAGE_ROOT=str(self.dest), AGE_MANIFEST=str(self.manifest)):
                transforms = Path(__file__).resolve().parents[1] / "ab/nn/transform"
                args = ("age-regression", "agedb", "Resize_ColorJit_Flip_Blur", transforms)
                loaded = load_dataset(*args)
                _, _, train, test = loaded
                val = loaded.val_set
                self.assertIs(val, test.val_set)
                self.assertIs(test, val.held_out_test)
                _, _, _, raw_test = load_dataset(*args, test_only=True)
                self.assertEqual(raw_test.rows, test.rows)
                self.assertEqual(raw_test.val_set.rows, val.rows)
                self.assertEqual([ds.rows for ds in (train,val,test)], [[r] for r in self.rows])
                self.assertNotEqual(train.transform, val.transform)
                image, age = test[0]
                self.assertEqual(age.item(), 11)
                self.assertTrue(torch.equal(image, test[0][0]))
                with Image.open(self.source/self.records[2]["source_filename"]) as original:
                    pix = np.asarray(original.convert("RGB").resize((224,224)), dtype=np.float32)/255
                expected = ((pix-np.array(NORM[0],np.float32))/np.array(NORM[1],np.float32)).transpose(2,0,1)
                np.testing.assert_array_equal(image.numpy(), expected)
                class Fixed(torch.nn.Module):
                    def forward(self, batch):
                        return torch.full((len(batch),1), 14.)
                predictions = predict_split(Fixed(), test, "cpu")
                _, report = evaluate(self.rows, "test", predictions)
                self.assertEqual(report["mae_years"], 3.)

    def test_corruption_missing_extra_and_conflict_preserve_existing(self):
        self.command("local","initial.json")
        directory = self.dest/"AgeDB"
        pixel = directory/self.records[0]["source_filename"]
        pixel.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError,"differs"):
            self.command("local","conflict.json")
        self.assertEqual(pixel.read_bytes(),b"damaged")
        (directory/self.records[1]["source_filename"]).unlink()
        (directory/"extra.png").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError,"1 invalid, 1 missing, 1 unexpected"):
            self.command("audit","broken.json")
        broken = json.loads((self.root/"broken.json").read_text())
        self.assertEqual(broken["images_decoded"],1)
        self.assertEqual(broken["status"],"failed")

    def test_cross_split_byte_pixel_and_perceptual_groups(self):
        a,b,c = self.remote.values()
        data = a.read_bytes()
        b.write_bytes(data)
        c.write_bytes(data+b"trailing metadata")
        report = self.command("local","duplicates.json")
        self.assertEqual(report["byte_cross_split_groups"],1)
        self.assertEqual(len(report["byte_duplicates"][0]),2)
        self.assertEqual(len(report["rgb_pixel_duplicates"][0]),3)
        self.assertEqual(report["near_duplicate_review"]["cross_split_hash_pairs"],1)
        self.assertEqual(near_candidates({0:["x"], (1<<21)|1:["y"], 15:["z"]}), [(0,(1<<21)|1)])
