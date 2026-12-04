"""Single-domain GATE inference adapter. Use a reference bank from the same checkpoint."""
from types import SimpleNamespace

import numpy as np
import torch

from ab.nn.util.gate.model import GATE

K = {"clap": 42, "morph": 2, "ageDB": 18, "utk": 58, "cacd": 58}


def supported_hyperparameters():
    return set()


class Net(GATE):
    def __init__(self, in_shape, out_shape, prm, device):
        dataset = prm["dataset"]
        if tuple(in_shape[-3:]) != (3, 224, 224) or tuple(out_shape) != (1,):
            raise ValueError("GATE-s expects RGB 224x224 input and one age output")
        ranks = 102 if dataset == "ageDB" else 101
        super().__init__(SimpleNamespace(backbone="vitB16", ref_point_num=ranks, start_norm=False,
                                         num_layers=1, query_update_layers=[6, 7, 8], epsilon=1e-8,
                                         sigma_min=0.1, sigma_max=ranks))
        self.k = K[dataset]
        self.register_buffer("reference_embeddings", None, persistent=False)
        self.register_buffer("reference_years", None, persistent=False)
        self.to(device)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        self.load_state_dict(checkpoint["model"], strict=True)
        self.reference_embeddings = None
        self.reference_years = None
        self.eval()

    def embed(self, images):
        """The 512-dimensional rank token returned by the authors' forward method."""
        return super().forward(images)

    def set_reference(self, embeddings, years):
        if embeddings.ndim != 2 or embeddings.shape[1] != 512 or years.numel() != len(embeddings):
            raise ValueError("Expected one age per 512-dimensional reference embedding")
        if len(embeddings) < self.k or not torch.isfinite(embeddings).all() or not torch.isfinite(years).all():
            raise ValueError("Insufficient or non-finite reference data")
        self.reference_embeddings = embeddings.detach().to(self.ref_points)
        self.reference_years = years.detach().reshape(-1).to(self.ref_points)

    def predict_embeddings(self, queries):
        if self.reference_embeddings is None:
            raise RuntimeError("Build the labeled training reference bank first")
        indices = torch.topk(-torch.cdist(queries, self.reference_embeddings), self.k, dim=-1).indices
        # Match validate_AGE's float32 NumPy reduction and tie-to-even rounding.
        ages = self.reference_years[indices].detach().cpu().numpy()
        rounded = np.round(np.mean(ages, axis=1, dtype=np.float32, keepdims=True))
        return torch.from_numpy(rounded).to(queries.device)

    def forward(self, images):
        return self.predict_embeddings(self.embed(images))
