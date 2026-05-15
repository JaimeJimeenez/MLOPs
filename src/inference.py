import base64
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
import numpy as np

from src.config import (
    DEFAULT_CHECKPOINT_PATH,
    NUM_CLASSES,
    IMAGE_SIZE,
    DEFAULT_LATENT_DIM,
)

from src.model import CVAELightning


def load_model(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    latent_dim: int = DEFAULT_LATENT_DIM,
    device: str = "cpu",
):
    """
    Loads a trained CVAE model from a checkpoint.
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint not found at: {checkpoint_path}"
        )

    model = CVAELightning.load_from_checkpoint(
        checkpoint_path,
        latent_dim=latent_dim,
        map_location=device,
    )

    model.eval()
    model.to(device)

    return model


@torch.no_grad()
def generate_digits(
    model,
    digit: int,
    num_samples: int = 1,
    latent_dim: int = DEFAULT_LATENT_DIM,
    device: str = "cpu",
):
    """
    Generates MNIST-like images conditioned on a digit label.
    """
    if digit < 0 or digit >= NUM_CLASSES:
        raise ValueError("Digit must be between 0 and 9.")

    z = torch.randn(num_samples, latent_dim).to(device)
    labels = torch.full(
        size=(num_samples,),
        fill_value=digit,
        dtype=torch.long,
        device=device,
    )

    generated = model.model.decode(z, labels)
    generated = generated.view(num_samples, IMAGE_SIZE, IMAGE_SIZE)

    return generated.cpu()


def tensor_to_base64_image(tensor_image):
    """
    Converts a single generated tensor image into a base64 encoded PNG.
    """
    image_array = tensor_image.numpy()
    image_array = (image_array * 255).clip(0, 255).astype(np.uint8)

    image = Image.fromarray(image_array, mode="L")

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return image_base64


def generate_base64_images(
    model,
    digit: int,
    num_samples: int = 1,
    latent_dim: int = DEFAULT_LATENT_DIM,
    device: str = "cpu",
):
    """
    Generates base64 encoded PNG images.
    """
    tensors = generate_digits(
        model=model,
        digit=digit,
        num_samples=num_samples,
        latent_dim=latent_dim,
        device=device,
    )

    return [
        tensor_to_base64_image(tensor)
        for tensor in tensors
    ]