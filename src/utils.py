import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from src.config import REPORTS_DIR


def set_seed(seed: int = 42):
    """
    Sets random seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_directories():
    """
    Creates project output directories if they do not exist.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def save_generated_grid(
    images: torch.Tensor,
    output_path: Path = REPORTS_DIR / "generated_samples.png",
    nrow: int = 5,
):
    """
    Saves a grid of generated images.
    """
    ensure_directories()

    images = images.unsqueeze(1)

    grid = make_grid(
        images,
        nrow=nrow,
        normalize=True,
    )

    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0).numpy(), cmap="gray")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    return output_path