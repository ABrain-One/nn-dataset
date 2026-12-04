"""Compare the released CLAP checkpoint's Gaussian head with GATE Figure 5."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import PIL
import pypdf
import torch

from ab.nn.nn.GATES import Net
from ab.nn.transform.gate_eval import read_face, transform
from ab.nn.util.gate_clap import REVISION, file_hash


PAPER_SHA256 = "49a9f59f87739f7c4b128ca0a646eb1a163d7b262b6fa56e94727bc3fc384e10"
# Visible portraits on PDF page 6 in row order, with the printed Gaussian parameters.
PANELS = (
    (15, "easy", "/Im91", 16.08, 3.44), (15, "hard", "/Im92", 19.94, 6.80),
    (24, "easy", "/Im90", 24.28, 4.17), (24, "hard", "/Im88", 29.39, 13.24),
    (50, "easy", "/Im94", 49.05, 5.26), (50, "hard", "/Im93", 48.71, 8.98),
)


@torch.inference_mode()
def compare(paper, checkpoint):
    if file_hash(paper) != PAPER_SHA256:
        raise ValueError("The object identifiers refer to the CVPR Findings camera-ready PDF.")
    model = Net((3, 224, 224), (1,), {"dataset": "clap"}, "cpu")
    model.load_checkpoint(checkpoint)
    model.eval()
    preprocess = transform()
    rows = []
    with pypdf.PdfReader(paper) as reader, TemporaryDirectory() as tmp:
        page = reader.pages[5]
        for age, difficulty, name, paper_mu, paper_sigma in PANELS:
            # PDF image extraction accounts for the embedded CMYK color representation.
            rgb = page.images[name].image.convert("RGB")
            path = Path(tmp) / "portrait.png"
            rgb.save(path)
            features, _ = model.forward_features(preprocess(read_face(path)).unsqueeze(0))
            mu, sigma = model.predict_mu_sigma(features)
            rows.append({
                "figure_age": age, "panel": difficulty, "pdf_object": name,
                "size": list(rgb.size), "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "printed_mu": paper_mu, "printed_sigma": paper_sigma,
                "checkpoint_mu": mu.item(), "checkpoint_sigma": sigma.item(),
            })
    return {
        "source_commit": REVISION, "paper_sha256": PAPER_SHA256,
        "checkpoint_sha256": file_hash(checkpoint), "device": "cpu",
        "torch": str(torch.__version__), "opencv": cv2.__version__,
        "pypdf": pypdf.__version__, "pillow": PIL.__version__, "panels": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.paper, args.checkpoint), indent=2))
