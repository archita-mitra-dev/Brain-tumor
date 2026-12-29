"""Phase 6: Grad-CAM heatmap showing what drove a prediction.

Usage: python phase6_gradcam.py path/to/scan.jpg
"""
import sys

import matplotlib
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import config
from phase3_data import build_transform, load_image
from phase4_train import DEVICE, load_model


def explain(model, image):
    """Return (class scores, heatmap overlay) for a cropped RGB PIL image."""
    x = build_transform()(image).unsqueeze(0).to(DEVICE)
    features = model.features(x)
    logits = model.classifier(torch.flatten(model.avgpool(features), 1))
    predicted = logits.argmax(1).item()
    # autograd.grad leaves no gradients behind on the model's parameters
    grad = torch.autograd.grad(logits[0, predicted], features)[0]

    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * features).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=image.size[::-1], mode="bilinear", align_corners=False)
    cam = (cam / (cam.max() + 1e-8)).squeeze().detach().cpu().numpy()

    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    overlay = Image.fromarray((0.6 * np.asarray(image) + 0.4 * heat).astype(np.uint8))
    scores = dict(zip(config.CLASSES, logits.softmax(1)[0].tolist()))
    return scores, overlay


def main(path):
    scores, overlay = explain(load_model(), load_image(path))
    overlay.save(config.OUT_DIR / "gradcam.png")
    print(max(scores, key=scores.get), scores)


if __name__ == "__main__":
    main(sys.argv[1])
