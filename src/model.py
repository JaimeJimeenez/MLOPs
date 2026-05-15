import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from src.config import (
    INPUT_DIM,
    NUM_CLASSES,
    DEFAULT_LATENT_DIM,
    DEFAULT_HIDDEN_DIM_1,
    DEFAULT_HIDDEN_DIM_2,
    DEFAULT_LEARNING_RATE,
)


class ConditionalVAE(nn.Module):
    """
    Conditional Variational Autoencoder for MNIST.

    The model receives an image and a digit label.
    The label is one-hot encoded and concatenated to the input.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        num_classes: int = NUM_CLASSES,
        latent_dim: int = DEFAULT_LATENT_DIM,
        hidden_dim_1: int = DEFAULT_HIDDEN_DIM_1,
        hidden_dim_2: int = DEFAULT_HIDDEN_DIM_2,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        encoder_input_dim = input_dim + num_classes

        self.encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(hidden_dim_2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim_2, latent_dim)

        decoder_input_dim = latent_dim + num_classes

        self.decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, hidden_dim_2),
            nn.ReLU(),
            nn.Linear(hidden_dim_2, hidden_dim_1),
            nn.ReLU(),
            nn.Linear(hidden_dim_1, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x, labels):
        x = x.view(x.size(0), -1)
        labels_one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        encoder_input = torch.cat([x, labels_one_hot], dim=1)

        hidden = self.encoder(encoder_input)

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick:
        z = mu + std * epsilon
        """
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def decode(self, z, labels):
        labels_one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        decoder_input = torch.cat([z, labels_one_hot], dim=1)

        reconstruction = self.decoder(decoder_input)
        return reconstruction

    def forward(self, x, labels):
        mu, logvar = self.encode(x, labels)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z, labels)

        return reconstruction, mu, logvar


class CVAELightning(pl.LightningModule):
    """
    PyTorch Lightning module for training the Conditional VAE.
    """

    def __init__(
        self,
        latent_dim: int = DEFAULT_LATENT_DIM,
        learning_rate: float = DEFAULT_LEARNING_RATE,
    ):
        super().__init__()

        self.save_hyperparameters()

        self.model = ConditionalVAE(latent_dim=latent_dim)
        self.learning_rate = learning_rate

    def forward(self, x, labels):
        return self.model(x, labels)

    def vae_loss(self, reconstruction, x, mu, logvar):
        x = x.view(x.size(0), -1)

        bce = F.binary_cross_entropy(
            reconstruction,
            x,
            reduction="sum",
        )

        kld = -0.5 * torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp()
        )

        loss = bce + kld

        return loss, bce, kld

    def training_step(self, batch, batch_idx):
        x, labels = batch

        reconstruction, mu, logvar = self.forward(x, labels)
        loss, bce, kld = self.vae_loss(reconstruction, x, mu, logvar)

        batch_size = x.size(0)

        self.log("train_loss", loss / batch_size, prog_bar=True)
        self.log("train_bce", bce / batch_size)
        self.log("train_kld", kld / batch_size)

        return loss / batch_size

    def validation_step(self, batch, batch_idx):
        x, labels = batch

        reconstruction, mu, logvar = self.forward(x, labels)
        loss, bce, kld = self.vae_loss(reconstruction, x, mu, logvar)

        batch_size = x.size(0)

        self.log("val_loss", loss / batch_size, prog_bar=True)
        self.log("val_bce", bce / batch_size)
        self.log("val_kld", kld / batch_size)

        return loss / batch_size

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(),
            lr=self.learning_rate,
        )