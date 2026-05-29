import argparse

import torch
from torchvision.utils import save_image

from config import CHECKPOINT_DIR, GRIDS_DIR, DEVICE
from models import Generator, create_noise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--num_images", type=int, default=32)

    args = parser.parse_args()

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    generator = Generator().to(device)

    checkpoint_path = (
        CHECKPOINT_DIR
        / args.dataset
        / f"generator_epoch_{args.epoch}.pth"
    )

    generator.load_state_dict(
        torch.load(checkpoint_path, map_location=device)
    )

    generator.eval()

    output_dir = GRIDS_DIR / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    noise = create_noise(args.num_images, device)

    with torch.no_grad():
        fake_images = generator(noise)

    save_path = output_dir / f"generated_grid_epoch_{args.epoch}.png"

    save_image(
        fake_images,
        save_path,
        nrow=8,
        normalize=True
    )

    print(f"Saved generated grid to {save_path}")


if __name__ == "__main__":
    main()
