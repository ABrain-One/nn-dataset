"""GPU dataset cache: keep a whole image dataset on the GPU as uint8 and run the transform there, per batch.

For small fixed-size datasets (CIFAR-10/100, MNIST, SVHN, ...) the CPU input pipeline (PIL decode, per-sample
transforms, collate, host-to-device copy) dominates the wall-clock time of short training runs. This module
replaces torch DataLoader by GpuCachedLoader when the dataset is eligible:

  1. the base dataset holds its raw images in one array/tensor (.data) of dtype uint8 with a fixed shape,
     and its labels in .targets or .labels (torch Subset wrappers are resolved to indices);
  2. the transform runs on a batched uint8 GPU tensor and gives the same output shape and dtype as the
     CPU pipeline; this is checked on a few real samples before the cache is used (dry run);
  3. the raw uint8 data fits a VRAM budget (default 25% of free memory); train and test splits are counted
     together, and the same raw array is uploaded only once per process (train/val share CIFAR's train array);
  4. no custom collate_fn and no target_transform.

How each transform step is applied to a batch:
  - FAST: hand-written batched kernels with a fresh random draw per sample (RandomCrop, horizontal/vertical flip);
  - deterministic steps (Resize, CenterCrop, Pad, Normalize, Grayscale, ToTensor, ...): whole batch at once;
  - every other step, i.e. any random/augmentation transform (RandomRotation, ColorJitter, RandomResizedCrop,
    RandomErasing, AutoAugment, ... and future ones): generic fallback that calls the transform itself on
    chunks of NN_GPU_CACHE_CHUNK samples (default 8), so there is one random draw per chunk. Set
    NN_GPU_CACHE_CHUNK=1 for exact per-sample randomness. Unknown steps are treated as random, so a new
    augmentation can never share one draw across a whole batch.

Everything else keeps the standard DataLoader. Each decision is printed with the reason and the bytes.
Switch: environment variable NN_GPU_CACHE=1 (default off, so behaviour is unchanged unless asked for).
"""
import math
import os

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.v2 as T2
import torchvision.transforms.v2.functional as F
from torch.utils.data import Subset

ENV_FLAG = 'NN_GPU_CACHE'
VRAM_FRACTION = float(os.environ.get('NN_GPU_CACHE_VRAM_FRACTION', '0.25'))


def chunk_size():
    """Samples that share one random draw in the generic fallback (1 = exact per-sample randomness)."""
    return max(1, int(os.environ.get('NN_GPU_CACHE_CHUNK', '8')))


# steps that need no randomness: applied to the whole batch in one call
_DETERMINISTIC = (T.Resize, T.CenterCrop, T.Pad, T.Normalize, T.Grayscale, T.ConvertImageDtype, T.ToTensor,
                  T.PILToTensor, T2.Resize, T2.CenterCrop, T2.Pad, T2.Normalize, T2.Grayscale, T2.ToImage,
                  T2.ToDtype)

# id(raw array) -> (raw array kept alive, uint8 tensor on GPU in N,C,H,W)
_UPLOADED = {}
_PLANNED_BYTES = 0


def enabled():
    return os.environ.get(ENV_FLAG, '0').lower() in ('1', 'true', 'yes', 'on')


def _resolve(ds):
    """(base dataset, indices or None) through nested torch Subsets."""
    idx = None
    while isinstance(ds, Subset):
        sub = np.asarray(ds.indices, dtype=np.int64)
        idx = sub if idx is None else sub[idx]
        ds = ds.dataset
    return ds, idx


def _labels(base):
    for name in ('targets', 'labels'):
        y = getattr(base, name, None)
        if y is not None:
            return y
    return None


def _nchw_layout(data):
    """How to bring raw data to N,C,H,W: 'nhw' (gray), 'nhwc' or 'nchw'; None if unclear."""
    if data.ndim == 3:
        return 'nhw'
    if data.ndim == 4:
        last, second = data.shape[-1], data.shape[1]
        if last in (1, 3, 4) and second not in (1, 3, 4):
            return 'nhwc'
        if second in (1, 3, 4) and last not in (1, 3, 4):
            return 'nchw'
    return None


def _to_nchw(data, layout):
    """uint8 CPU tensor in N,C,H,W from the raw .data array (or a slice of it)."""
    x = data if isinstance(data, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(data))
    if layout == 'nhw':
        x = x.unsqueeze(1)
    elif layout == 'nhwc':
        x = x.permute(0, 3, 1, 2)
    return x.contiguous()


def _steps(transform):
    if transform is None:
        return None, 'no transform (raw PIL output)'
    if isinstance(transform, (T.Compose, T2.Compose)):
        return list(transform.transforms), None
    return [transform], None


def _dry_run(plan, n=4):
    """None if the GPU path works on the first n samples like the CPU pipeline, else the reason it does not."""
    base, data, steps = plan['base'], plan['data'], plan['steps']
    picks = list(range(min(n, len(data))))
    gpu_devices = [plan['device'].index or 0]
    try:
        with torch.random.fork_rng(devices=gpu_devices):  # the check must not change the training random stream
            cpu = [base[i][0] for i in picks]
            sel = picks if isinstance(data, np.ndarray) else torch.as_tensor(picks)
            gpu = apply_steps(_to_nchw(data[sel], plan['layout']).to(plan['device']), steps)
    except Exception as e:  # e.g. a PIL-only Lambda or a step without tensor support
        return f'transform does not run on GPU tensors ({type(e).__name__}: {str(e)[:80]})'
    if not all(isinstance(c, torch.Tensor) for c in cpu) or not isinstance(gpu, torch.Tensor):
        return 'transform output is not a single tensor per sample'
    if tuple(gpu.shape) != (len(picks),) + tuple(cpu[0].shape) or gpu.dtype != cpu[0].dtype:
        return f'GPU output {tuple(gpu.shape[1:])} {gpu.dtype} differs from CPU {tuple(cpu[0].shape)} {cpu[0].dtype}'
    return None


def check(ds, device=None):
    """(plan dict or None, reason string). The plan is what GpuCachedLoader needs."""
    if device is None:
        device = torch.device('cuda') if torch.cuda.is_available() else None
    if device is None or device.type != 'cuda':
        return None, 'no CUDA device'
    if getattr(ds, 'collate_fn', None) is not None:
        return None, 'custom collate_fn'
    base, idx = _resolve(ds)
    data = getattr(base, 'data', None)
    if data is None:
        return None, f'{type(base).__name__} has no .data array (files are loaded lazily)'
    if isinstance(data, torch.Tensor):
        dtype_ok = data.dtype == torch.uint8
    else:
        data = np.asarray(data) if isinstance(data, (list, tuple)) else data
        dtype_ok = isinstance(data, np.ndarray) and data.dtype == np.uint8
    if not dtype_ok:
        return None, f'.data dtype is not uint8 ({getattr(data, "dtype", type(data))})'
    layout = _nchw_layout(data)
    if layout is None:
        return None, f'unclear image layout {tuple(data.shape)}'
    y = _labels(base)
    if y is None or len(y) != len(data):
        return None, 'no per-sample .targets/.labels'
    steps, why = _steps(getattr(base, 'transform', None))
    if steps is None:
        return None, why
    if getattr(base, 'target_transform', None) is not None:
        return None, 'target_transform set'
    nbytes = int(np.prod(data.shape))
    already = id(data) in _UPLOADED
    free, _ = torch.cuda.mem_get_info(device)
    budget = VRAM_FRACTION * (free + sum(t.numel() for _, t in _UPLOADED.values()))
    if not already and _PLANNED_BYTES + nbytes > budget:
        return None, f'{nbytes / 2**20:.0f} MB raw does not fit budget {budget / 2**20:.0f} MB'
    plan = dict(base=base, data=data, idx=idx, layout=layout, labels=y, steps=steps, device=device, nbytes=nbytes)
    why = _dry_run(plan)
    if why is not None:
        return None, why
    generic = [type(t).__name__ for t in steps if type(t) not in _FAST and type(t) not in _DETERMINISTIC]
    return plan, (f'ok, {nbytes / 2**20:.1f} MB raw uint8' + (' (already on GPU)' if already else '') +
                  (f'; chunked random steps (chunk {chunk_size()}): {", ".join(generic)}' if generic else ''))


def _upload(plan):
    global _PLANNED_BYTES
    data = plan['data']
    key = id(data)
    if key not in _UPLOADED:
        _UPLOADED[key] = (data, _to_nchw(data, plan['layout']).to(plan['device'], non_blocking=True))
        _PLANNED_BYTES += plan['nbytes']
    return _UPLOADED[key][1]


def _pad_args(t):
    """torchvision Pad/RandomCrop padding, fill and mode as accepted by v2 F.pad on tensors (incl. tuple fill)."""
    padding = [t.padding] if isinstance(t.padding, int) else list(t.padding)
    fill = (list(t.fill) if isinstance(t.fill, (tuple, list)) else t.fill) if t.padding_mode == 'constant' else None
    return padding, fill, t.padding_mode


def _random_crop(x, size, generator=None):
    """Independent random crop per sample. x: B,C,H,W."""
    b, c, h, w = x.shape
    th, tw = (size, size) if isinstance(size, int) else tuple(size)
    if (h, w) == (th, tw):
        return x
    dev = x.device
    oy = torch.randint(0, h - th + 1, (b,), device=dev, generator=generator)
    ox = torch.randint(0, w - tw + 1, (b,), device=dev, generator=generator)
    rows = (oy[:, None] + torch.arange(th, device=dev))[:, :, None]  # B,th,1
    cols = (ox[:, None] + torch.arange(tw, device=dev))[:, None, :]  # B,1,tw
    bi = torch.arange(b, device=dev)[:, None, None]
    return x.permute(0, 2, 3, 1)[bi, rows, cols].permute(0, 3, 1, 2)  # B,C,th,tw


def _flip(x, p, dim, generator=None):
    m = torch.rand(x.shape[0], device=x.device, generator=generator) < p
    return torch.where(m[:, None, None, None], x.flip(dim), x)


def _fast_random_crop(t, x, generator):
    if t.pad_if_needed:
        return None  # rare option: handled by the generic chunked fallback
    if t.padding is not None:
        padding, fill, mode = _pad_args(t)
        x = F.pad(x, padding, fill=fill, padding_mode=mode)
    return _random_crop(x, t.size, generator)


# random steps with a hand-written batched kernel: exact per-sample randomness at full speed.
# A kernel may return None to hand the step to the generic fallback. Add more here when measurement shows a gain.
_FAST = {
    T.RandomCrop: _fast_random_crop,
    T.RandomHorizontalFlip: lambda t, x, g: _flip(x, t.p, -1, g),
    T.RandomVerticalFlip: lambda t, x, g: _flip(x, t.p, -2, g),
}


def _deterministic(t, x):
    if isinstance(t, (T.ToTensor, T.PILToTensor)):  # these only accept PIL/ndarray; on a uint8 batch:
        return x.float().div_(255.0) if isinstance(t, T.ToTensor) and x.dtype == torch.uint8 else x
    if isinstance(t, T.Resize):  # antialias like PIL, so GPU and CPU results agree
        return F.resize(x, t.size, interpolation=t.interpolation, max_size=t.max_size, antialias=True)
    if isinstance(t, T.Pad):  # v1 Pad rejects tuple fill on tensors; v2 F.pad accepts it
        padding, fill, mode = _pad_args(t)
        return F.pad(x, padding, fill=fill, padding_mode=mode)
    if isinstance(t, T.Normalize):
        mean = torch.as_tensor(t.mean, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        std = torch.as_tensor(t.std, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        return (x - mean) / std
    return t(x)


def apply_steps(x, steps, generator=None, chunk=None):
    """Run the torchvision steps on a uint8 B,C,H,W batch on the GPU; returns the model input."""
    chunk = chunk_size() if chunk is None else max(1, int(chunk))
    for t in steps:
        fast = _FAST.get(type(t))
        out = fast(t, x, generator) if fast is not None else None
        if out is not None:
            x = out
        elif type(t) in _DETERMINISTIC:  # exact type: a subclass might add randomness
            x = _deterministic(t, x)
        else:  # generic fallback for any random step: a fresh draw per chunk of samples
            x = torch.cat([t(c) for c in x.split(chunk)])
    return x


class GpuCachedLoader:
    """Drop-in for DataLoader over a cached dataset: yields (inputs, labels) already on the GPU."""

    def __init__(self, ds, batch_size, shuffle, plan, generator=None):
        self.dataset = ds
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.steps = plan['steps']
        self.device = plan['device']
        self.generator = generator
        self.x = _upload(plan)
        idx = plan['idx']
        self.idx = None if idx is None else torch.as_tensor(idx, device=self.device)
        y = plan['labels']
        y = y if isinstance(y, torch.Tensor) else torch.as_tensor(np.asarray(y))
        self.y = y.to(self.device).long()
        self.n = len(self.y) if self.idx is None else len(self.idx)

    def __len__(self):
        return math.ceil(self.n / self.batch_size)

    def __iter__(self):
        order = torch.randperm(self.n, device=self.device, generator=self.generator) if self.shuffle \
            else torch.arange(self.n, device=self.device)
        if self.idx is not None:
            order = self.idx[order]
        for b in order.split(self.batch_size):
            yield apply_steps(self.x[b], self.steps, self.generator), self.y[b]


def make_loader(ds, batch_size, shuffle, fallback, name=''):
    """GpuCachedLoader if NN_GPU_CACHE is on and ds is eligible, else fallback() (the standard DataLoader)."""
    if not enabled():
        return fallback()
    plan, why = check(ds)
    tag = f'[gpu-cache]{" " + name if name else ""}'
    if plan is None:
        print(f'{tag} standard DataLoader: {why}')
        return fallback()
    print(f'{tag} {type(plan["base"]).__name__}: {why}')
    return GpuCachedLoader(ds, batch_size, shuffle, plan)
