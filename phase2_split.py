"""Phase 2: remove duplicates and leakage, then create train/val/test lists."""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def main():
    index = pd.read_csv(config.OUT_DIR / "index.csv")

    test = index[index.split == "Testing"].drop_duplicates("hash")
    pool = index[(index.split == "Training") & ~index.hash.isin(test.hash)]
    pool = pool.drop_duplicates("hash")

    train, val = train_test_split(
        pool, test_size=config.VAL_FRACTION, stratify=pool.label, random_state=config.SEED
    )
    for name, frame in (("train", train), ("val", val), ("test", test)):
        frame.to_csv(config.OUT_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)}  {frame.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
