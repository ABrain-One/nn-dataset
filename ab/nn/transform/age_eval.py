"""Deterministic image geometry for the LEMUR facial-age loaders."""
from torchvision import transforms as T


def for_training_transform(training, norm):
    # Retain the spatial sizes used by the repository's PIL training pipelines.
    geometry = []
    for operation in getattr(training, "transforms", ()):
        if isinstance(operation, (T.Resize, T.CenterCrop)):
            geometry.append(operation)
        elif isinstance(operation, (T.RandomCrop, T.RandomResizedCrop)):
            geometry.append(T.CenterCrop(operation.size))
    return T.Compose([*geometry, T.ToTensor(), T.Normalize(*norm)])


def transform(norm):
    return T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(*norm)])
