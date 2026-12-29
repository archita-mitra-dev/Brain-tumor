"""Phase 4: transfer learning with EfficientNet-B0."""
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torchvision import models

import config
from phase3_data import make_loader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(pretrained=False):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(config.CLASSES))
    return model.to(DEVICE)


def load_model():
    model = build_model()
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=DEVICE, weights_only=True))
    return model.eval()


def run_epoch(model, loader, loss_fn, optimizer=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if frozen:
        model.features.eval()  # keep batch-norm statistics fixed too
    total_loss, targets, preds = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            targets += labels.tolist()
            preds += logits.argmax(1).tolist()
    return total_loss / len(targets), f1_score(targets, preds, average="macro")


def main():
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    train_loader, val_loader = make_loader("train"), make_loader("val")
    model = build_model(config.PRETRAINED)
    loss_fn = nn.CrossEntropyLoss()
    best_f1, stale = -1.0, 0

    stages = [(config.HEAD_EPOCHS, 1e-3, True), (config.FINETUNE_EPOCHS, 1e-4, False)]
    for epochs, lr, frozen in stages:
        for param in model.features.parameters():
            param.requires_grad = not frozen
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4
        )
        stale = 0
        for epoch in range(epochs):
            _, train_f1 = run_epoch(model, train_loader, loss_fn, optimizer, frozen)
            val_loss, val_f1 = run_epoch(model, val_loader, loss_fn)
            print(f"{'head' if frozen else 'full'} {epoch + 1}/{epochs}  "
                  f"train_f1={train_f1:.4f}  val_loss={val_loss:.4f}  val_f1={val_f1:.4f}")
            if val_f1 > best_f1:
                best_f1, stale = val_f1, 0
                torch.save(model.state_dict(), config.MODEL_PATH)
            else:
                stale += 1
                if stale >= config.PATIENCE:
                    break


if __name__ == "__main__":
    main()
