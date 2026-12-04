import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from ab.nn.metric.mae import Net as LemurMAE
from ab.nn.nn.GATES import Net
from ab.nn.transform.gate_eval import MEAN, STD, read_face, transform
from ab.nn.util.age_manifest import audit
from ab.nn.util.gate_clap import read_list, run


class GateTests(unittest.TestCase):
    def test_filelist_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "face.png"
            pixels = np.random.default_rng(1).integers(0, 256, (37, 65, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(path), pixels))
            x = transform()(read_face(path))
            # Independent array implementation of the released pipeline.
            expected = cv2.resize(pixels[:, :, ::-1], (256, 256))[16:240, 16:240] / 255.0
            expected = ((expected - MEAN) / STD).transpose(2, 0, 1)
            np.testing.assert_allclose(x.numpy(), expected, atol=1e-6)
            self.assertTrue(torch.equal(x, transform()(read_face(path))))
            index = root / "trainval.txt"
            index.write_text("image mean std folder\nface.png 35.75 2.6 train\n", encoding="utf8")
            rows = read_list(index, "train")
            self.assertEqual(rows[0]["path"], "train/face.png")
            self.assertEqual(float(rows[0]["age_years"]), 35.75)
            with self.assertRaises(ValueError):
                audit(rows + read_list(index, "test"))

    @torch.inference_mode()
    def test_embedding_neighbors_and_lemur_metric(self):
        torch.manual_seed(999)
        model = Net((1, 3, 224, 224), (1,), {"dataset": "morph"}, "cpu").eval()
        x = torch.zeros(1, 3, 224, 224)
        z = model.embed(x)
        self.assertEqual(tuple(z.shape), (1, 512))
        self.assertTrue(torch.isfinite(z).all())
        with self.assertRaises(RuntimeError):
            model.predict_embeddings(z)
        with self.assertRaises(ValueError):
            model.set_reference(z, torch.tensor([20.]))
        # Mean of closest two labels is 20.5. NumPy rounds this tie to even.
        model.set_reference(torch.cat([z, z + 1, z + 2]), torch.tensor([20., 21., 99.]))
        prediction = model(x)
        self.assertEqual(tuple(prediction.shape), (1, 1))
        self.assertEqual(prediction.item(), 20.)
        metric = LemurMAE()
        metric.update(prediction, torch.tensor([[23.]]))
        self.assertEqual(metric.get_mae(), 3.)

    @unittest.skipUnless(os.environ.get("GATE_CLAP_CHECKPOINT"), "official weights are opt-in")
    @torch.inference_mode()
    def test_official_clap_checkpoint(self):
        model = Net((3, 224, 224), (1,), {"dataset": "clap"}, "cpu")
        model.load_checkpoint(os.environ["GATE_CLAP_CHECKPOINT"])
        features = model.embed(torch.zeros(1, 3, 224, 224))
        self.assertEqual(tuple(features.shape), (1, 512))
        self.assertTrue(torch.isfinite(features).all())

    @unittest.skipUnless(all(os.environ.get(key) for key in
                             ("GATE_SOURCE", "CLIP_SOURCE", "GATE_CLAP_CHECKPOINT")),
                         "supply both pinned upstream source directories and official weights")
    @torch.inference_mode()
    def test_pinned_author_forward_parity(self):
        visual = runpy.run_path(str(Path(os.environ["CLIP_SOURCE"]) / "model.py"))["VisionTransformer"]

        class OfflineBase(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.encoder = visual(224, 16, 768, 12, 12, 512)

        source = Path(os.environ["GATE_SOURCE"]) / "networks/GATE.py"
        with patch.dict(sys.modules, {"networks.base": SimpleNamespace(BaseModel=OfflineBase)}):
            upstream = runpy.run_path(str(source))["GATE"]
        cfg = SimpleNamespace(backbone="vitB16", ref_point_num=101, start_norm=False,
                              query_update_layers=[6, 7, 8], num_layers=1, epsilon=1e-8,
                              sigma_min=.1, sigma_max=101)
        checkpoint = os.environ["GATE_CLAP_CHECKPOINT"]
        reference = upstream(cfg).eval()
        reference.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
        inputs = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(999))
        expected = reference(inputs)
        del reference
        adapter = Net((3, 224, 224), (1,), {"dataset": "clap"}, "cpu")
        adapter.load_checkpoint(checkpoint)
        actual = adapter.embed(inputs)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)

    @unittest.skipUnless(os.environ.get("GATE_CLAP_CHECKPOINT"), "official weights are opt-in")
    def test_clap_pipeline_with_synthetic_images(self):
        # Exercise the published k and real checkpoint. The labels below test arithmetic.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(checkpoint=Path(os.environ["GATE_CLAP_CHECKPOINT"]),
                                   image_root=root, trainval=root / "trainval.txt", test=root / "test.txt",
                                   output=root / "smoke", device="cpu", batch_size=4, smoke=True)
            for split, n, index in [("train", 42, args.trainval), ("test", 1, args.test)]:
                (root / split).mkdir()
                lines = ["image mean std folder"]
                for i in range(n):
                    pixels = np.full((32, 48, 3), i * 5, np.uint8)
                    self.assertTrue(cv2.imwrite(str(root / split / f"{i}.png"), pixels))
                    lines.append(f"{i}.png {i + 1} 1.0 {split}")
                index.write_text("\n".join(lines), encoding="utf8")
            report = run(args)
            # All 42 years from 1 to 42 are retrieved. round(21.5) == 22.
            self.assertEqual(report["mae_years"], 21.)
            self.assertEqual(report["fold"], "smoke")
            self.assertEqual(report["epsilon_error"], 1.0)
            self.assertEqual(report["manifest_audit"]["images_per_split"], {"train": 42, "test": 1})
            self.assertEqual({p.name for p in args.output.iterdir()},
                             {"manifest.csv", "predictions.csv", "summary.json"})
