"""GPU dataset cache (ab/nn/util/GpuCache.py): parity with the CPU pipeline on a fixed seed. No downloads.

A small CIFAR-like dataset (uint8 .data in N,H,W,C, .targets, PIL in __getitem__) is pushed through the standard
CPU path (dataset[i]) and through the GPU path (GpuCache.apply_steps on the raw batch). Needs CUDA, else skipped.
"""
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from ab.nn.util import GpuCache

NORM = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))


class TinyImages(torch.utils.data.Dataset):
    """Same storage and __getitem__ as torchvision CIFAR10, with random smooth images."""

    def __init__(self, transform, n=512, size=32, seed=0):
        rng = np.random.default_rng(seed)
        base = rng.integers(0, 256, (n, size // 4, size // 4, 3), dtype=np.uint8)
        self.data = np.ascontiguousarray(base.repeat(4, 1).repeat(4, 2))  # blocky images: resize-friendly
        self.targets = rng.integers(0, 10, n).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.data[i])), self.targets[i]


def cpu_batch(ds, n=None):
    return torch.stack([ds[i][0] for i in range(n or len(ds))])


def gpu_batch(ds, chunk=None, n=None):
    x = torch.from_numpy(ds.data[:n]).permute(0, 3, 1, 2).contiguous().cuda()
    return GpuCache.apply_steps(x, list(ds.transform.transforms), chunk=chunk).cpu()


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class GpuCacheParityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_off_by_default_uses_standard_loader(self):
        ds = TinyImages(T.Compose([T.ToTensor()]), n=8)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('NN_GPU_CACHE', None)
            loader = GpuCache.make_loader(ds, 4, False, lambda: 'standard')
        self.assertEqual(loader, 'standard')

    def test_deterministic_pipeline_matches_cpu(self):
        # LEMUR-style: crop, edge padding with tuple fill, resize, normalize
        ds = TinyImages(T.Compose([T.CenterCrop(28), T.Pad(2, fill=(99, 122, 251), padding_mode='edge'),
                                   T.Pad(1, fill=(10, 20, 30)), T.Resize((64, 64)), T.ToTensor(), T.Normalize(*NORM)]))
        cpu, gpu = cpu_batch(ds), gpu_batch(ds)
        self.assertEqual(cpu.shape, gpu.shape)
        self.assertEqual(cpu.dtype, gpu.dtype)
        # only resize interpolation differs (PIL vs tensor antialias): small, and zero on average
        self.assertLess((cpu - gpu).abs().mean().item(), 0.01)
        self.assertLess((cpu - gpu).mean().abs().item(), 0.005)

    def test_without_resize_is_exact(self):
        ds = TinyImages(T.Compose([T.CenterCrop(24), T.Pad(4), T.ToTensor(), T.Normalize(*NORM)]))
        self.assertTrue(torch.allclose(cpu_batch(ds), gpu_batch(ds), atol=1e-5))

    def test_random_pipeline_same_distribution_as_cpu(self):
        # fast kernels (crop, flip) + generic chunked fallback (rotation, jitter, sharpness, erasing)
        tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.RandomRotation(15),
                        T.ColorJitter(0.3, 0.3, 0.3), T.RandomAdjustSharpness(1.5, p=0.5), T.ToTensor(),
                        T.Normalize(*NORM), T.RandomErasing(p=0.5)])
        ds = TinyImages(tf, n=2048)
        torch.manual_seed(0)
        cpu = cpu_batch(ds)
        torch.manual_seed(0)
        gpu = gpu_batch(ds)
        self.assertEqual(cpu.shape, gpu.shape)
        for stat in (lambda z: z.mean((0, 2, 3)), lambda z: z.std((0, 2, 3))):
            self.assertTrue(torch.allclose(stat(cpu), stat(gpu), atol=0.03), (stat(cpu), stat(gpu)))
        torch.manual_seed(0)
        again = gpu_batch(ds)
        self.assertTrue(torch.equal(gpu, again), 'GPU path must be reproducible with a fixed seed')

    def test_chunk_controls_random_draws(self):
        # RandomGrayscale has no fast kernel, so it takes the generic fallback
        ds = TinyImages(T.Compose([T.RandomGrayscale(p=0.5), T.ToTensor()]), n=1024)
        gray = lambda z: (z[:, 0] == z[:, 1]).flatten(1).all(1) & (z[:, 1] == z[:, 2]).flatten(1).all(1)
        g8 = gray(gpu_batch(ds, chunk=8)).view(-1, 8)
        self.assertTrue(((g8.sum(1) == 0) | (g8.sum(1) == 8)).all(), 'one draw per chunk of 8')
        g1 = gray(gpu_batch(ds, chunk=1))
        self.assertTrue(0.4 < g1.float().mean().item() < 0.6)
        mixed = g1.view(-1, 8).sum(1)
        self.assertTrue(((mixed > 0) & (mixed < 8)).any(), 'chunk 1 draws per sample')

    def test_unsupported_transform_falls_back(self):
        pil_only = T.Compose([T.Lambda(lambda img: img.convert('L')), T.ToTensor()])
        tuple_out = T.Compose([T.FiveCrop(16), T.Lambda(lambda crops: torch.stack([T.ToTensor()(c) for c in crops]))])
        for tf in (pil_only, tuple_out):
            with patch.dict(os.environ, {'NN_GPU_CACHE': '1'}):
                loader = GpuCache.make_loader(TinyImages(tf, n=8), 4, False, lambda: 'standard')
            self.assertEqual(loader, 'standard')

    def test_loader_yields_gpu_batches_and_labels(self):
        ds = TinyImages(T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(*NORM)]), n=100)
        with patch.dict(os.environ, {'NN_GPU_CACHE': '1'}):
            loader = GpuCache.make_loader(ds, 32, False, lambda: 'standard')
        self.assertIsInstance(loader, GpuCache.GpuCachedLoader)
        batches = list(loader)
        self.assertEqual(len(batches), 4)
        self.assertEqual(torch.cat([y for _, y in batches]).cpu().tolist(), ds.targets)
        self.assertTrue(all(x.is_cuda and x.dtype == torch.float32 for x, _ in batches))


if __name__ == '__main__':
    unittest.main()
