from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models
from torchvision.transforms import functional as F

from data import grayscale

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def backbone(name, device, checkpoints=None):
    constructor, weights = BACKBONES[name]
    if checkpoints is None:
        model = constructor(weights=weights)
    else:
        import hashlib

        path = Path(checkpoints) / weights.url.rsplit("/", 1)[-1]
        expected = path.stem.rsplit("-", 1)[-1]
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(expected):
            raise ValueError(f"Checkpoint hash mismatch for {path.name}")
        model = constructor(weights=None)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.requires_grad_(False).eval().to(device)


def prepare(source, clahe=False, augmentation_seed=None):
    image = grayscale(source)
    if clahe:
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = Image.fromarray(enhanced.apply(np.asarray(image)))
    image = image.resize((224, 224), Image.Resampling.BILINEAR).convert("RGB")
    if augmentation_seed is not None:
        rng = np.random.default_rng(augmentation_seed)
        shift = [int(value) for value in rng.integers(-7, 8, 2)]
        image = F.affine(image, float(rng.uniform(-8, 8)), shift,
                         float(rng.uniform(0.96, 1.04)), [0.0, 0.0],
                         interpolation=F.InterpolationMode.BILINEAR)
    return F.normalize(F.to_tensor(image), MEAN, STD)


@torch.inference_mode()
def embeddings(model, batch):
    tensor = model.maxpool(model.relu(model.bn1(model.conv1(batch))))
    tensor = model.layer2(model.layer1(tensor))
    tensor = model.layer3(tensor)
    middle = model.avgpool(tensor)
    final = model.avgpool(model.layer4(tensor))
    return middle.flatten(1), final.flatten(1)


def extract(model, data, rows, device, batch_size, clahe=False, augmented=False, seed=42):
    middle, final = [], []
    for start in range(0, len(rows), batch_size):
        batch = torch.stack([
            prepare(data / row["path"], clahe, seed + start + offset if augmented else None)
            for offset, row in enumerate(rows[start:start + batch_size])
        ]).to(device)
        first, second = embeddings(model, batch)
        middle.append(first.cpu().numpy())
        final.append(second.cpu().numpy())
    return np.concatenate(middle), np.concatenate(final)
