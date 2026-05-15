import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import wandb

from pytorch_lightning.loggers import WandbLogger


def create_wandb_logger(config):
    return WandbLogger(
        project=config.project_name,
        name=config.run_name,
        log_model=config.log_model,
        config={
            "latent_dim": config.latent_dim,
            "learning_rate": config.learning_rate,
            "batch_size": config.batch_size,
            "max_epochs": config.max_epochs,
            "model": "ConditionalVAE",
            "dataset": "MNIST",
            "optimizer": "Adam",
            "loss": "BCE + KL Divergence",
        }
    )


def log_generated_digits(model, latent_dim: int, num_samples_per_digit: int = 10):
    model.eval()

    device = model.device

    fig, axes = plt.subplots(
        10,
        num_samples_per_digit,
        figsize=(12, 12)
    )

    with torch.no_grad():
        for digit in range(10):
            z = torch.randn(num_samples_per_digit, latent_dim).to(device)

            y = torch.full(
                size=(num_samples_per_digit,),
                fill_value=digit,
                dtype=torch.long,
                device=device,
            )

            generated_images = model.model.decode(z, y)
            generated_images = generated_images.view(-1, 28, 28).cpu().numpy()

            for i in range(num_samples_per_digit):
                axes[digit, i].imshow(generated_images[i], cmap="gray")
                axes[digit, i].axis("off")

                if digit == 0:
                    axes[digit, i].set_title(str(i + 1))

                if i == 0:
                    axes[digit, i].text(
                        -5,
                        14,
                        f"Digit {digit}",
                        fontsize=10,
                        va="center",
                        ha="right",
                    )

    plt.tight_layout()

    wandb.log({
        "generated/digits_grid": wandb.Image(
            fig,
            caption="Generated digits conditioned by class"
        )
    })

    plt.close(fig)


def log_reconstructions(model, datamodule, num_images: int = 10):
    model.eval()

    device = model.device

    val_loader = datamodule.val_dataloader()
    x, y = next(iter(val_loader))

    x = x.to(device)
    y = y.to(device)

    with torch.no_grad():
        recon_x, _, _ = model(x, y)

    original_images = x[:num_images].cpu()
    reconstructed_images = recon_x[:num_images].view(-1, 1, 28, 28).cpu()

    fig, axes = plt.subplots(
        2,
        num_images,
        figsize=(12, 3)
    )

    for i in range(num_images):
        axes[0, i].imshow(original_images[i].squeeze(), cmap="gray")
        axes[0, i].axis("off")
        axes[0, i].set_title(f"Real {y[i].item()}")

        axes[1, i].imshow(reconstructed_images[i].squeeze(), cmap="gray")
        axes[1, i].axis("off")
        axes[1, i].set_title("Recon")

    plt.tight_layout()

    wandb.log({
        "reconstruction/original_vs_reconstructed": wandb.Image(
            fig,
            caption="Original images vs reconstructed images"
        )
    })

    plt.close(fig)


def log_results_table(config, trainer):
    results_table = wandb.Table(
        columns=[
            "run_name",
            "latent_dim",
            "learning_rate",
            "batch_size",
            "epochs",
            "final_train_loss",
            "final_val_loss",
            "final_val_bce",
            "final_val_kld",
        ]
    )

    metrics = trainer.callback_metrics

    final_train_loss = metrics.get("train/loss")
    final_val_loss = metrics.get("val/loss")
    final_val_bce = metrics.get("val/bce")
    final_val_kld = metrics.get("val/kld")

    results_table.add_data(
        config.run_name,
        config.latent_dim,
        config.learning_rate,
        config.batch_size,
        config.max_epochs,
        final_train_loss.item() if final_train_loss is not None else None,
        final_val_loss.item() if final_val_loss is not None else None,
        final_val_bce.item() if final_val_bce is not None else None,
        final_val_kld.item() if final_val_kld is not None else None,
    )

    wandb.log({
        "results/summary_table": results_table
    })


def log_model_artifact(model_path: str, artifact_name: str = "cvae-mnist-model"):
    artifact = wandb.Artifact(
        name=artifact_name,
        type="model",
        description="Trained Conditional VAE model for MNIST generation"
    )

    artifact.add_file(model_path)
    wandb.log_artifact(artifact)