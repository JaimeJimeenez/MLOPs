import torch

from src.model import CVAELightning


def test_cvae_forward_shapes():
    latent_dim = 20
    batch_size = 4

    model = CVAELightning(latent_dim=latent_dim)

    x = torch.randn(batch_size, 1, 28, 28)
    labels = torch.tensor([0, 1, 2, 3])

    reconstruction, mu, logvar = model(x, labels)

    assert reconstruction.shape == (batch_size, 784)
    assert mu.shape == (batch_size, latent_dim)
    assert logvar.shape == (batch_size, latent_dim)


def test_cvae_loss_is_scalar():
    latent_dim = 20
    batch_size = 4

    model = CVAELightning(latent_dim=latent_dim)

    x = torch.rand(batch_size, 1, 28, 28)
    labels = torch.tensor([0, 1, 2, 3])

    reconstruction, mu, logvar = model(x, labels)

    loss, bce, kld = model.vae_loss(reconstruction, x, mu, logvar)

    assert loss.dim() == 0
    assert bce.dim() == 0
    assert kld.dim() == 0