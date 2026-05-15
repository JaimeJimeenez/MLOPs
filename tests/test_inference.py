import pytest
import torch

from src.model import CVAELightning
from src.inference import generate_digits, tensor_to_base64_image


def test_generate_digits_shape():
    model = CVAELightning(latent_dim=20)

    generated = generate_digits(
        model=model,
        digit=5,
        num_samples=3,
        latent_dim=20,
    )

    assert generated.shape == (3, 28, 28)


def test_generate_digits_invalid_digit():
    model = CVAELightning(latent_dim=20)

    with pytest.raises(ValueError):
        generate_digits(
            model=model,
            digit=12,
            num_samples=1,
            latent_dim=20,
        )


def test_tensor_to_base64_image():
    tensor_image = torch.rand(28, 28)

    image_base64 = tensor_to_base64_image(tensor_image)

    assert isinstance(image_base64, str)
    assert len(image_base64) > 0