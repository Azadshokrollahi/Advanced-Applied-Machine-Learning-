import argparse
import json
import math

import numpy as np
import torch
from scipy import linalg
from torch.utils.data import DataLoader
from torchvision.models import inception_v3, Inception_V3_Weights
import torch.nn.functional as F
from tqdm import tqdm

from config import (
    CHECKPOINT_DIR,
    FID_DIR,
    NUM_FID_IMAGES,
    DEVICE,
    BATCH_SIZE,
)

from dataset import get_dataset
from models import Generator, create_noise


def get_inception_model(device):
    weights = Inception_V3_Weights.DEFAULT
    model = inception_v3(weights=weights, transform_input=False)
    model.fc = torch.nn.Identity()
    model.eval()
    model.to(device)
    return model


def preprocess_for_inception(images):
    images = images.repeat(1, 3, 1, 1)

    images = F.interpolate(
        images,
        size=(299, 299),
        mode="bilinear",
        align_corners=False
    )

    return images


def get_activations_from_real(dataset_name, model, device):
    dataset = get_dataset(dataset_name)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    activations = []

    with torch.no_grad():
        count = 0

        for images, _ in tqdm(loader, desc="Real activations"):
            images = images.to(device)
            images = preprocess_for_inception(images)

            features = model(images)
            activations.append(features.cpu().numpy())

            count += images.size(0)

            if count >= NUM_FID_IMAGES:
                break

    activations = np.concatenate(activations, axis=0)
    return activations[:NUM_FID_IMAGES]


def get_activations_from_fake(dataset_name, epoch, model, device):
    generator = Generator().to(device)

    checkpoint_path = (
        CHECKPOINT_DIR
        / dataset_name
        / f"generator_epoch_{epoch}.pth"
    )

    generator.load_state_dict(
        torch.load(checkpoint_path, map_location=device)
    )

    generator.eval()

    activations = []
    batches = math.ceil(NUM_FID_IMAGES / BATCH_SIZE)

    with torch.no_grad():
        for _ in tqdm(range(batches), desc="Fake activations"):
            noise = create_noise(BATCH_SIZE, device)
            images = generator(noise)
            images = preprocess_for_inception(images)

            features = model(images)
            activations.append(features.cpu().numpy())

    activations = np.concatenate(activations, axis=0)
    return activations[:NUM_FID_IMAGES]


def calculate_fid(real_acts, fake_acts):
    mu1 = np.mean(real_acts, axis=0)
    sigma1 = np.cov(real_acts, rowvar=False)

    mu2 = np.mean(fake_acts, axis=0)
    sigma2 = np.cov(fake_acts, rowvar=False)

    diff = mu1 - mu2

    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)

    return float(fid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--epoch", type=int, required=True)

    args = parser.parse_args()

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    FID_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = FID_DIR / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    inception = get_inception_model(device)

    real_acts = get_activations_from_real(
        args.dataset,
        inception,
        device
    )

    fake_acts = get_activations_from_fake(
        args.dataset,
        args.epoch,
        inception,
        device
    )

    fid = calculate_fid(real_acts, fake_acts)

    result = {
        "dataset": args.dataset,
        "epoch": args.epoch,
        "num_images": NUM_FID_IMAGES,
        "fid": fid
    }

    with open(output_dir / f"fid_epoch_{args.epoch}.json", "w") as f:
        json.dump(result, f, indent=4)

    print(f"FID for {args.dataset} epoch {args.epoch}: {fid:.4f}")


if __name__ == "__main__":
    main()
