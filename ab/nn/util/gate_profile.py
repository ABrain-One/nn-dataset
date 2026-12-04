"""Measure the public GATE-s checkpoint at the input size used in Table 6."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis
from torch import nn

from ab.nn.nn.GATES import Net
from ab.nn.util.gate_clap import REVISION, file_hash


class ImageEncoder(nn.Module):
    """Trace the authors' image-to-embedding forward pass without a reference bank."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.embed(image)


@torch.inference_mode()
def measure(checkpoint):
    model = Net((3, 224, 224), (1,), {"dataset": "clap"}, "cpu")
    model.load_checkpoint(checkpoint)
    encoder = ImageEncoder(model).eval()
    image = torch.zeros(1, 3, 224, 224)
    # Fused native MHA hides the decoder's linear projections from fvcore.
    # Trace both graph layouts with identical weights and report unsupported ops.
    original_fastpath = torch.backends.mha.get_fastpath_enabled()
    traces = {}
    try:
        for enabled in (True, False):
            torch.backends.mha.set_fastpath_enabled(enabled)
            analysis = FlopCountAnalysis(encoder, image)
            analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            traces["fastpath_on" if enabled else "fastpath_off"] = {
                "fvcore_operations": analysis.total(),
                "operations_by_type": dict(analysis.by_operator()),
                "unsupported_operator_calls": dict(analysis.unsupported_ops()),
            }
    finally:
        torch.backends.mha.set_fastpath_enabled(original_fastpath)
    return {
        "model": "GATE-s CLAP2015", "source_commit": REVISION,
        "checkpoint_sha256": file_hash(checkpoint),
        "torch": torch.__version__, "fvcore": version("fvcore"),
        "input_shape": list(image.shape), "device": "cpu", "dtype": str(image.dtype),
        "parameters": sum(p.numel() for p in model.parameters()),
        "traces": traces,
        "convention": "fvcore defaults, one fused multiply-add counted as one FLOP",
        "scope": "one image through the embedding network, excludes KNN and image decoding",
        "published_table_6": {"parameters_millions": 100.172, "flops_billions": 18.656},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(measure(args.checkpoint), indent=2))
