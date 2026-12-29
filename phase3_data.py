"""Phase 3: preprocessing, augmentation and data loaders."""
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config


def crop_to_head(image, threshold=15):
    """Trim the black border so the model can't use framing as a shortcut."""
    mask = image.convert("L").point(lambda p: 255 if p > threshold else 0)
    box = mask.getbbox()
    return image.crop(box) if box else image


def load_image(source):
    with Image.open(source) as image:
        return crop_to_head(image.convert("RGB"))


def build_transform(train=False):
    steps = [transforms.Resize((config.IMG_SIZE, config.IMG_SIZE))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(steps)


class MRIDataset(Dataset):
    def __init__(self, split):
        self.frame = pd.read_csv(config.OUT_DIR / f"{split}.csv")
        self.transform = build_transform(train=split == "train")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        return self.transform(load_image(row.path)), config.CLASSES.index(row.label)


def make_loader(split):
    return DataLoader(
        MRIDataset(split),
        batch_size=config.BATCH_SIZE,
        shuffle=split == "train",
        num_workers=config.NUM_WORKERS,
    )


if __name__ == "__main__":  # preview augmented training images
    from torchvision.utils import save_image

    images, _ = next(iter(make_loader("train")))
    save_image(images[:16], config.OUT_DIR / "sample_batch.png", nrow=4, normalize=True)
    print("Saved", config.OUT_DIR / "sample_batch.png")
