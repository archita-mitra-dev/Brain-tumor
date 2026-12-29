"""Phase 1: index every image and find corrupt files and duplicates."""
import hashlib

import pandas as pd
from PIL import Image

import config


def pixel_hash(path):
    """Hash decoded pixels, so copies with different file bytes still match."""
    with Image.open(path) as image:
        gray = image.convert("L")
        return hashlib.md5(str(gray.size).encode() + gray.tobytes()).hexdigest()


def main():
    rows = []
    for split in ("Training", "Testing"):
        for label in config.CLASSES:
            for path in sorted((config.DATA_DIR / split / label).glob("*.jpg")):
                try:
                    digest = pixel_hash(path)
                except OSError:
                    print("Skipping unreadable file:", path)
                    continue
                rows.append({"path": str(path), "split": split, "label": label, "hash": digest})
    if not rows:
        raise SystemExit(f"No images found under {config.DATA_DIR.resolve()}")

    index = pd.DataFrame(rows)
    index.to_csv(config.OUT_DIR / "index.csv", index=False)

    leaked = index.groupby("hash")["split"].nunique().gt(1).sum()
    print(index.groupby(["split", "label"]).size())
    print("Redundant copies:", index.duplicated("hash").sum())
    print("Images present in both Training and Testing:", leaked)


if __name__ == "__main__":
    main()
