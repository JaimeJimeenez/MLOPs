import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT_NAME,
    DEFAULT_EPOCHS,
    DEFAULT_LATENT_DIM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    MODELS_DIR,
    WANDB_PROJECT,
    WANDB_LOG_MODEL,
)

from src.data_module import MNISTDataModule
from src.model import CVAELightning

from src.wandb_utils import (
    create_wandb_logger,
    log_generated_digits,
    log_reconstructions,
    log_results_table,
    log_model_artifact,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Conditional VAE on MNIST with optional W&B tracking."
    )

    parser.add_argument(
        "--latent_dim",
        type=int,
        default=DEFAULT_LATENT_DIM,
        help="Dimension of the latent space.",
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help="Learning rate used by the Adam optimizer.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size used for training and validation.",
    )

    parser.add_argument(
        "--max_epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of training epochs.",
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of workers used by the DataLoader.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducibility.",
    )

    parser.add_argument(
        "--checkpoint_name",
        type=str,
        default=DEFAULT_CHECKPOINT_NAME,
        help="Name of the checkpoint file to save.",
    )

    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable logging to Weights & Biases.",
    )

    parser.add_argument(
        "--no_artifact",
        action="store_true",
        help="Disable model artifact logging in W&B.",
    )

    parser.add_argument(
        "--project_name",
        type=str,
        default=WANDB_PROJECT,
        help="W&B project name.",
    )

    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="W&B run name.",
    )

    parser.add_argument(
        "--log_model",
        action="store_true",
        default=WANDB_LOG_MODEL,
        help="Log model to W&B logger.",
    )

    return parser.parse_args()


def train(args: argparse.Namespace) -> Path:
    """
    Train the Conditional VAE and optionally log the experiment to W&B.

    Returns:
        Path to the saved checkpoint.
    """

    pl.seed_everything(args.seed, workers=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = MODELS_DIR / args.checkpoint_name

    datamodule = MNISTDataModule(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = CVAELightning(
        latent_dim=args.latent_dim,
        learning_rate=args.learning_rate,
    )

    logger = create_wandb_logger(args) if args.use_wandb else None

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        logger=logger,
        enable_progress_bar=True,
        deterministic=False,
    )

    trainer.fit(
        model=model,
        datamodule=datamodule,
    )

    trainer.save_checkpoint(checkpoint_path)

    if args.use_wandb:
        log_generated_digits(
            model=model,
            latent_dim=args.latent_dim,
        )

        log_reconstructions(
            model=model,
            datamodule=datamodule,
        )

        log_results_table(
            config=args,
            trainer=trainer,
        )

        if not args.no_artifact:
            log_model_artifact(
                model_path=str(checkpoint_path),
                artifact_name=f"cvae-mnist-latent-{args.latent_dim}",
            )

        import wandb
        wandb.finish()

    return checkpoint_path


def main() -> None:
    args = parse_args()

    checkpoint_path = train(args)

    print(f"Training finished.")
    print(f"Checkpoint saved at: {checkpoint_path}")

    if torch.cuda.is_available():
        print(f"CUDA device used: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA not available. Training was executed on CPU.")


if __name__ == "__main__":
    main()