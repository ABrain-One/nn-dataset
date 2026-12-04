"""Pinned GATE filelist preprocessing, shared by reference and query images."""
import cv2
from PIL import Image
from torchvision import transforms as T

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def transform(norm=None):
    return T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


def read_face(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cv2.resize(image, (256, 256), interpolation=cv2.INTER_LINEAR))
