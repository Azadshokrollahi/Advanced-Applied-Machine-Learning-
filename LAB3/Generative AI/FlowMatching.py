"""
Conditional Flow Matching for class-conditional MNIST generation.

This is a standalone companion to Diffusion_DDPM.py. It keeps the same small
class-conditional U-Net spirit, but replaces DDPM epsilon prediction and reverse
diffusion with Optimal Transport Conditional Flow Matching (OT-CFM).

Paper reference:
    Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le,
    "Flow Matching for Generative Modeling", arXiv:2210.02747 / ICLR 2023.

Useful links for checking the equations:
    https://arxiv.org/abs/2210.02747
    https://openreview.net/forum?id=PqvMRDCJT9t
    https://ar5iv.labs.arxiv.org/html/2210.02747

The training loss below follows the Conditional Flow Matching objective from
Section 3.2. The probability path is the Gaussian conditional path family from
Section 4, using the linear Optimal Transport path from Section 4.1, Example II.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Tuple

_CACHE_ROOT = Path(os.environ.get("TMPDIR", "/tmp"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import MNIST
from torchvision.utils import make_grid, save_image
from tqdm import tqdm


def make_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Continuous ODE time benefits from Fourier features, not just raw scalar t."""
    if t.ndim == 1:
        t = t[:, None]
    half_dim = dim // 2
    frequencies = torch.exp(
        torch.linspace(
            np.log(1.0),
            np.log(1000.0),
            half_dim,
            device=t.device,
            dtype=t.dtype,
        )
    )
    angles = t * frequencies[None, :] * 2.0 * torch.pi
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


class FlowResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.norm1 = make_group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.norm2 = make_group_norm(out_channels)
        self.cond_proj = nn.Linear(cond_dim, 2 * out_channels)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))

        # Unlike the DDPM tutorial block, this uses GroupNorm instead of
        # BatchNorm. A flow-matching sampler evaluates the same vector field many
        # times inside an ODE; per-sample normalization avoids dependence on
        # batch statistics and train/eval running averages.
        scale, shift = self.cond_proj(cond).view(x.shape[0], -1, 1, 1).chunk(2, dim=1)

        # FiLM modulation injects time/class information inside every residual
        # block. The DDPM tutorial injects conditioning mainly in the decoder,
        # but a velocity field v(x,t) changes with t throughout the whole ODE.
        h = h * (1.0 + scale) + shift
        h = self.act(h)
        return (self.skip(x) + h) / 1.41421356237


class UnetDown(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int) -> None:
        super().__init__()
        self.block = FlowResidualBlock(in_channels, out_channels, cond_dim)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.pool(self.block(x, cond))


class UnetUp(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        cond_dim: int,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, 2)
        self.block = FlowResidualBlock(out_channels + skip_channels, out_channels, cond_dim)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat((x, skip), dim=1)
        return self.block(x, cond)


class ContextUnet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_feat: int = 256,
        n_classes: int = 10,
        time_dim: int = 64,
        cond_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_feat = n_feat
        self.n_classes = n_classes
        self.time_dim = time_dim
        self.cond_dim = time_dim if cond_dim is None else cond_dim
        self.null_class = n_classes

        # DDPM tutorial code feeds scalar t into a small MLP. Flow matching uses
        # t as continuous ODE time, so sinusoidal features make smooth changes in
        # the vector field easier for the network to represent.
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )

        # Classifier-free guidance needs both conditional and unconditional
        # vector fields. A learned null class is clearer than the old DDPM
        # one-hot masking trick, and it gives the unconditional branch its own
        # trainable representation.
        self.class_embed = nn.Embedding(n_classes + 1, self.cond_dim)

        self.init_conv = FlowResidualBlock(in_channels, n_feat, self.cond_dim)
        self.down1 = UnetDown(n_feat, n_feat, self.cond_dim)
        self.down2 = UnetDown(n_feat, 2 * n_feat, self.cond_dim)
        self.bottleneck = FlowResidualBlock(2 * n_feat, 2 * n_feat, self.cond_dim)
        self.up1 = UnetUp(2 * n_feat, n_feat, n_feat, self.cond_dim)
        self.up2 = UnetUp(n_feat, n_feat, n_feat, self.cond_dim)
        self.out = nn.Sequential(
            make_group_norm(n_feat),
            nn.SiLU(),
            nn.Conv2d(n_feat, self.in_channels, 3, 1, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        t: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(sinusoidal_time_embedding(t, self.time_dim))
        null_labels = torch.full_like(c, self.null_class)
        class_labels = torch.where(context_mask.bool(), null_labels, c)
        cond = t_emb + self.class_embed(class_labels)

        x0 = self.init_conv(x, cond)
        down1 = self.down1(x0, cond)
        down2 = self.down2(down1, cond)
        hidden = self.bottleneck(down2, cond)
        up1 = self.up1(hidden, down1, cond)
        up2 = self.up2(up1, x0, cond)
        return self.out(up2)


class FlowMatching(nn.Module):
    def __init__(
        self,
        nn_model: nn.Module,
        device: torch.device | str,
        sigma_min: float = 1e-4,
        drop_prob: float = 0.1,
    ) -> None:
        super().__init__()
        if not 0.0 <= sigma_min < 1.0:
            raise ValueError("sigma_min must be in [0, 1).")

        self.device = torch.device(device)
        self.nn_model = nn_model.to(self.device)
        self.sigma_min = sigma_min
        self.drop_prob = drop_prob
        self.loss_mse = nn.MSELoss()

    def forward(self, x1: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Train with OT-CFM.

        With eps ~ N(0, I) and t ~ U(0, 1), the OT conditional path is
        x_t = t x_1 + sigma_t eps where sigma_t = 1 - (1 - sigma_min) t.
        Its conditional vector field target is u_t = x_1 - (1 - sigma_min) eps.
        """
        batch_size = x1.shape[0]
        t = torch.rand(batch_size, device=self.device)
        eps = torch.randn_like(x1)
        t_view = t.view(batch_size, 1, 1, 1)
        sigma_t = 1.0 - (1.0 - self.sigma_min) * t_view

        x_t = t_view * x1 + sigma_t * eps
        target_velocity = x1 - (1.0 - self.sigma_min) * eps

        context_mask = torch.bernoulli(
            torch.full_like(c, self.drop_prob, dtype=torch.float32)
        ).to(self.device)
        pred_velocity = self.nn_model(x_t, c, t, context_mask)
        return self.loss_mse(pred_velocity, target_velocity)

    @torch.no_grad()
    def guided_velocity(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        t: torch.Tensor,
        guide_w: float,
    ) -> torch.Tensor:
        n_sample = x.shape[0]
        context_mask = torch.zeros_like(c, dtype=torch.float32, device=self.device)

        x_double = x.repeat(2, 1, 1, 1)
        c_double = c.repeat(2)
        t_double = t.repeat(2)
        context_mask = context_mask.repeat(2)
        context_mask[n_sample:] = 1.0

        velocity = self.nn_model(x_double, c_double, t_double, context_mask)
        velocity_cond = velocity[:n_sample]
        velocity_uncond = velocity[n_sample:]
        return (1.0 + guide_w) * velocity_cond - guide_w * velocity_uncond

    @torch.no_grad()
    def sample(
        self,
        n_sample: int,
        size: Tuple[int, int, int],
        device: torch.device | str | None = None,
        guide_w: float = 0.0,
        n_sample_steps: int = 50,
        method: str = "euler",
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Generate samples by solving dx/dt = v_theta(x, t) from t=0 to t=1.

        Euler is the default because it is transparent and dependency-free.
        RK4 is included as a slightly stronger local ODE solver.
        """
        sample_device = self.device if device is None else torch.device(device)
        if sample_device != self.device:
            self.to(sample_device)
            self.device = sample_device

        if n_sample_steps < 1:
            raise ValueError("n_sample_steps must be at least 1.")
        if method not in {"euler", "rk4"}:
            raise ValueError("method must be 'euler' or 'rk4'.")

        self.eval()
        x = torch.randn(n_sample, *size, device=self.device)
        c = torch.arange(0, self.nn_model.n_classes, device=self.device)
        c = c.repeat((n_sample + c.shape[0] - 1) // c.shape[0])[:n_sample]
        dt = 1.0 / n_sample_steps
        store_every = max(1, n_sample_steps // 20)
        x_store: List[np.ndarray] = [x.detach().cpu().numpy()]

        for step in range(n_sample_steps):
            t_value = step / n_sample_steps
            t = torch.full((n_sample,), t_value, device=self.device)
            print(f"sampling flow step {step + 1}/{n_sample_steps}", end="\r")

            if method == "euler":
                x = x + dt * self.guided_velocity(x, c, t, guide_w)
            else:
                half_t = torch.full((n_sample,), t_value + 0.5 * dt, device=self.device)
                next_t = torch.full((n_sample,), t_value + dt, device=self.device)
                k1 = self.guided_velocity(x, c, t, guide_w)
                k2 = self.guided_velocity(x + 0.5 * dt * k1, c, half_t, guide_w)
                k3 = self.guided_velocity(x + 0.5 * dt * k2, c, half_t, guide_w)
                k4 = self.guided_velocity(x + dt * k3, c, next_t, guide_w)
                x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            if (step + 1) % store_every == 0 or step == n_sample_steps - 1:
                x_store.append(x.detach().cpu().numpy())

        print()
        return x, np.array(x_store)


def resolve_device(device_name: str) -> torch.device:
    requested = device_name.lower()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    has_cuda = torch.cuda.is_available()

    if requested == "auto":
        if has_mps:
            return torch.device("mps")
        if has_cuda:
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps":
        if has_mps:
            return torch.device("mps")
        print("MPS was requested but is not available in this runtime; using CPU.")
        return torch.device("cpu")
    if requested == "cuda":
        if has_cuda:
            return torch.device("cuda")
        print("CUDA was requested but is not available in this runtime; using CPU.")
        return torch.device("cpu")
    if requested == "cpu":
        return torch.device("cpu")

    raise ValueError("device must be one of auto, mps, cuda, or cpu.")


def initialize_model(
    device: torch.device | str,
    n_feat: int = 128,
    n_classes: int = 10,
    time_dim: int = 64,
    cond_dim: int | None = None,
    sigma_min: float = 1e-4,
    drop_prob: float = 0.1,
) -> FlowMatching:
    device = torch.device(device)
    model = FlowMatching(
        nn_model=ContextUnet(
            in_channels=1,
            n_feat=n_feat,
            n_classes=n_classes,
            time_dim=time_dim,
            cond_dim=cond_dim,
        ),
        device=device,
        sigma_min=sigma_min,
        drop_prob=drop_prob,
    )
    return model.to(device)


def parse_guide_weights(raw: str) -> List[float]:
    weights = []
    for value in raw.split(","):
        value = value.strip()
        if value:
            weights.append(float(value))
    if not weights:
        raise argparse.ArgumentTypeError("Expected at least one guidance weight.")
    return weights


def save_samples(
    model: FlowMatching,
    labels: torch.Tensor,
    images: torch.Tensor,
    out_dir: Path,
    epoch: int,
    guide_weights: Iterable[float],
    n_classes: int,
    n_sample: int,
    sample_steps: int,
    sample_method: str,
) -> None:
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    size = (1, 28, 28)

    for guide_w in guide_weights:
        x_gen, _ = model.sample(
            n_sample=n_sample,
            size=size,
            guide_w=guide_w,
            n_sample_steps=sample_steps,
            method=sample_method,
        )

        x_real = torch.empty_like(x_gen)
        for k in range(n_classes):
            class_indices = (labels == k).nonzero(as_tuple=False).flatten()
            for j in range(max(1, n_sample // n_classes)):
                target_idx = k + j * n_classes
                if target_idx >= n_sample:
                    continue
                source_idx = class_indices[j % len(class_indices)] if len(class_indices) else 0
                x_real[target_idx] = images[source_idx]

        x_all = torch.cat([x_gen.clamp(0.0, 1.0), x_real.clamp(0.0, 1.0)])
        grid = make_grid(x_all, nrow=n_classes)
        output = out_dir / f"image_ep{epoch}_w{guide_w}.png"
        save_image(grid, output)
        print(f"saved image at {output}")


def train_mnist(
    device: torch.device,
    epochs: int,
    batch_size: int,
    steps: int | None,
    sample_steps: int,
    n_classes: int,
    n_feat: int,
    time_dim: int,
    cond_dim: int | None,
    lr: float,
    sigma_min: float,
    guide_weights: List[float],
    out_dir: Path,
    data_dir: Path,
    save_model: bool,
    sample_method: str,
) -> FlowMatching:
    model = initialize_model(
        device=device,
        n_feat=n_feat,
        n_classes=n_classes,
        time_dim=time_dim,
        cond_dim=cond_dim,
        sigma_min=sigma_min,
    )
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = MNIST(data_dir, train=True, download=True, transform=transform)
    if n_classes < 10:
        keep_indices = [
            idx
            for idx, label in enumerate(dataset.targets)
            if int(label) < n_classes
        ]
        dataset = Subset(dataset, keep_indices)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_sample = 4 * n_classes
    global_step = 0

    for epoch in range(epochs):
        print(f"epoch {epoch}")
        model.train()
        loss_ema = None
        pbar = tqdm(dataloader)

        for x, c in pbar:
            if steps is not None and global_step >= steps:
                break

            optimizer.zero_grad()
            x = x.to(device)
            c = c.to(device)
            loss = model(x, c)
            loss.backward()
            optimizer.step()

            loss_value = loss.item()
            loss_ema = loss_value if loss_ema is None else 0.95 * loss_ema + 0.05 * loss_value
            pbar.set_description(f"loss: {loss_ema:.4f}")
            global_step += 1

        with torch.no_grad():
            save_samples(
                model=model,
                labels=c,
                images=x,
                out_dir=out_dir,
                epoch=epoch,
                guide_weights=guide_weights,
                n_classes=n_classes,
                n_sample=n_sample,
                sample_steps=sample_steps,
                sample_method=sample_method,
            )

        if steps is not None and global_step >= steps:
            break

    if save_model:
        out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = out_dir / "flow_matching_mnist.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": {
                    "n_classes": n_classes,
                    "n_feat": n_feat,
                    "time_dim": time_dim,
                    "cond_dim": time_dim if cond_dim is None else cond_dim,
                    "sigma_min": sigma_min,
                    "drop_prob": model.drop_prob,
                },
            },
            checkpoint,
        )
        print(f"saved model at {checkpoint}")

    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an MNIST OT-CFM model using the Diffusion_DDPM U-Net.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional maximum number of optimizer steps across all epochs.",
    )
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--n-classes", type=int, default=10)
    parser.add_argument("--n-feat", type=int, default=128)
    parser.add_argument("--time-dim", type=int, default=64)
    parser.add_argument("--cond-dim", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--sigma-min", type=float, default=1e-4)
    parser.add_argument("--guide-weights", type=parse_guide_weights, default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--out-dir", type=Path, default=Path("data/flow_matching"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--sample-method", default="euler", choices=["euler", "rk4"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    train_mnist(
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        steps=args.steps,
        sample_steps=args.sample_steps,
        n_classes=args.n_classes,
        n_feat=args.n_feat,
        time_dim=args.time_dim,
        cond_dim=args.cond_dim,
        lr=args.lr,
        sigma_min=args.sigma_min,
        guide_weights=args.guide_weights,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        save_model=args.save_model,
        sample_method=args.sample_method,
    )


if __name__ == "__main__":
    main()
