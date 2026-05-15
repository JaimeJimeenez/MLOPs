import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.config import DATA_DIR, DEFAULT_BATCH_SIZE, DEFAULT_NUM_WORKERS


class MNISTDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for MNIST.

    It handles downloading, preprocessing and creating dataloaders.
    """

    def __init__(
        self,
        data_dir=DATA_DIR,
        batch_size: int = DEFAULT_BATCH_SIZE,
        num_workers: int = DEFAULT_NUM_WORKERS,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.transform = transforms.Compose([
            transforms.ToTensor()
        ])

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def prepare_data(self):
        """
        Downloads MNIST if it is not already available.
        """
        datasets.MNIST(
            root=self.data_dir,
            train=True,
            download=True,
            transform=self.transform,
        )

        datasets.MNIST(
            root=self.data_dir,
            train=False,
            download=True,
            transform=self.transform,
        )

    def setup(self, stage=None):
        """
        Creates train, validation and test datasets.
        """
        if stage in ("fit", None):
            full_train = datasets.MNIST(
                root=self.data_dir,
                train=True,
                download=False,
                transform=self.transform,
            )

            train_size = int(0.9 * len(full_train))
            val_size = len(full_train) - train_size

            self.train_dataset, self.val_dataset = random_split(
                full_train,
                [train_size, val_size],
            )

        if stage in ("test", "predict", None):
            self.test_dataset = datasets.MNIST(
                root=self.data_dir,
                train=False,
                download=False,
                transform=self.transform,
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

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )