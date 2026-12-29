"""Phase 5: one final evaluation on the untouched test set."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

import config
from phase3_data import make_loader
from phase4_train import DEVICE, load_model


def main():
    model = load_model()
    targets, preds = [], []
    with torch.no_grad():
        for images, labels in make_loader("test"):
            preds += model(images.to(DEVICE)).argmax(1).tolist()
            targets += labels.tolist()

    ids = range(len(config.CLASSES))
    report = classification_report(
        targets, preds, labels=ids, target_names=config.CLASSES, digits=4, zero_division=0
    )
    print(report)
    (config.OUT_DIR / "test_report.txt").write_text(report)
    ConfusionMatrixDisplay.from_predictions(
        targets, preds, labels=ids, display_labels=config.CLASSES, cmap="Blues"
    )
    plt.tight_layout()
    plt.savefig(config.OUT_DIR / "confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
