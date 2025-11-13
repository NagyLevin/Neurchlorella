from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T

import lightning as L


class ImageClassificationDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: Path, transform=None, is_test: bool = False):
        self.df = df.reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform
        self.is_test = is_test

        self.has_target = ("TARGET" in self.df.columns) and (not self.is_test)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # use amp image as input
        amp_rel_path = row["amp_path"]
        img_path = self.image_root / amp_rel_path

        # IMPORTANT CHANGE: load as RGB (3 channels) directly
        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)
        else:
            img = T.ToTensor()(img)

        # no more manual repeat, img is already [3, H, W]

        if self.has_target:
            target = int(row["TARGET"])
            return img, target
        else:
            sample_id = int(row["ID"])
            return img, sample_id


class ImageDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir: str = "data",
        train_csv: str = "train.csv",
        batch_size: int = 32,
        num_workers: int = 4,
        val_split: float = 0.2,
        seed: int = 42,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.train_csv = self.data_dir / train_csv

        self.image_train_dir = self.data_dir / "train"

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split
        self.seed = seed

        # Transforms (ImageNet-style normalization)
        self.train_transform = T.Compose([
            T.Resize((128, 128)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(10),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        self.val_transform = T.Compose([
            T.Resize((128, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def prepare_data(self):
        pass

    def setup(self, stage: Optional[str] = None):
        train_df = pd.read_csv(self.train_csv)

        full_train_dataset = ImageClassificationDataset(
            df=train_df,
            image_root=self.image_train_dir,
            transform=self.train_transform,
            is_test=False,
        )

        val_size = int(len(full_train_dataset) * self.val_split)
        train_size = len(full_train_dataset) - val_size

        self.train_dataset, self.val_dataset = random_split(
            full_train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.seed),
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
