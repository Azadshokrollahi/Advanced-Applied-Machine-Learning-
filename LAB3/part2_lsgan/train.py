import json
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image
from tqdm import tqdm

from config import (
    DATASETS,
    CHECKPOINT_DIR,
    SAMPLES_DIR,
    PLOTS_DIR,
    GRIDS_DIR,
    NUM_EPOCHS,
    LEARNING_RATE,
    BETA1,
    BETA2,
    SAMPLE_INTERVAL,
    CHECKPOINT_INTERVAL,
    SEED,
    DEVICE,
)

from dataset import get_dataloader
from models import Generator, Discriminator, weights_init, create_noise


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_losses(g_losses, d_losses, save_path):
    plt.figure()
    plt.plot(g_losses, label="Generator Loss")
    plt.plot(d_losses, label="Discriminator Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("LSGAN Training Loss")
    plt.savefig(save_path)
    plt.close()


def train_one_dataset(dataset_name):
    print(f"\nTraining LSGAN on {dataset_name}")

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataloader = get_dataloader(dataset_name)

    checkpoint_dir = CHECKPOINT_DIR / dataset_name
    samples_dir = SAMPLES_DIR / dataset_name
    plots_dir = PLOTS_DIR / dataset_name
    grids_dir = GRIDS_DIR / dataset_name

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    grids_dir.mkdir(parents=True, exist_ok=True)

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    generator.apply(weights_init)
    discriminator.apply(weights_init)

    criterion = nn.MSELoss()

    optimizer_g = optim.Adam(
        generator.parameters(),
        lr=LEARNING_RATE,
        betas=(BETA1, BETA2)
    )

    optimizer_d = optim.Adam(
        discriminator.parameters(),
        lr=LEARNING_RATE,
        betas=(BETA1, BETA2)
    )

    fixed_noise = create_noise(32, device)

    g_losses = []
    d_losses = []

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0

        loop = tqdm(dataloader, desc=f"{dataset_name} Epoch {epoch}/{NUM_EPOCHS}")

        for real_images, _ in loop:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            optimizer_d.zero_grad()

            real_outputs = discriminator(real_images)
            real_loss = criterion(real_outputs, real_labels)

            noise = create_noise(batch_size, device)
            fake_images = generator(noise)

            fake_outputs = discriminator(fake_images.detach())
            fake_loss = criterion(fake_outputs, fake_labels)

            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            optimizer_d.step()

            optimizer_g.zero_grad()

            fake_outputs_for_g = discriminator(fake_images)
            g_loss = criterion(fake_outputs_for_g, real_labels)

            g_loss.backward()
            optimizer_g.step()

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()

            loop.set_postfix(
                D_loss=d_loss.item(),
                G_loss=g_loss.item()
            )

        avg_d_loss = epoch_d_loss / len(dataloader)
        avg_g_loss = epoch_g_loss / len(dataloader)

        d_losses.append(avg_d_loss)
        g_losses.append(avg_g_loss)

        print(
            f"Epoch [{epoch}/{NUM_EPOCHS}] "
            f"D Loss: {avg_d_loss:.4f}, "
            f"G Loss: {avg_g_loss:.4f}"
        )

        if epoch % SAMPLE_INTERVAL == 0 or epoch == 1:
            generator.eval()
            with torch.no_grad():
                samples = generator(fixed_noise)
                save_image(
                    samples,
                    samples_dir / f"epoch_{epoch}.png",
                    nrow=8,
                    normalize=True
                )
            generator.train()

        if epoch % CHECKPOINT_INTERVAL == 0 or epoch == NUM_EPOCHS:
            torch.save(
                generator.state_dict(),
                checkpoint_dir / f"generator_epoch_{epoch}.pth"
            )

            torch.save(
                discriminator.state_dict(),
                checkpoint_dir / f"discriminator_epoch_{epoch}.pth"
            )

    history = {
        "generator_loss": g_losses,
        "discriminator_loss": d_losses
    }

    with open(plots_dir / "loss_history.json", "w") as f:
        json.dump(history, f, indent=4)

    plot_losses(
        g_losses,
        d_losses,
        plots_dir / "loss_curve.png"
    )

    generator.eval()
    with torch.no_grad():
        final_noise = create_noise(32, device)
        final_images = generator(final_noise)

        save_image(
            final_images,
            grids_dir / "final_grid_32_images.png",
            nrow=8,
            normalize=True
        )

    print(f"Finished training {dataset_name}")


def main():
    set_seed(SEED)

    for dataset_name in DATASETS:
        train_one_dataset(dataset_name)


if __name__ == "__main__":
    main()
