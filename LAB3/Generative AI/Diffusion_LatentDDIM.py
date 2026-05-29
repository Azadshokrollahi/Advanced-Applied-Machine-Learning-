"""
Latent-space DDIM for class-conditional MNIST generation.

This is a small pedagogical analogue of latent diffusion / Stable Diffusion's
two-stage setup, but without text conditioning. The important idea is not the
size of the model; it is the division of labor:

1. A first-stage autoencoder learns a lower-dimensional image representation.
   Stable Diffusion uses a powerful VAE here; this script uses a tiny
   convolutional VAE because MNIST is simple and the goal is to expose the
   mechanics.
2. A diffusion model trains in that latent space instead of pixel space. This
   makes the denoising problem cheaper and lets the U-Net operate on semantic
   image codes rather than every pixel.
3. At sampling time, DDIM produces a latent, then the frozen decoder maps that
   latent back to an image.

This is still class-conditional, using MNIST digit labels and classifier-free
guidance. It deliberately omits the text encoder and cross-attention blocks that
make Stable Diffusion text-to-image; without those parts, the script shows the
latent diffusion core without the extra conditioning machinery.

References:
    Ho et al., "Denoising Diffusion Probabilistic Models", arXiv:2006.11239.
    Song et al., "Denoising Diffusion Implicit Models", arXiv:2010.02502.
    Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion
    Models", arXiv:2112.10752.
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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.animation import FuncAnimation, PillowWriter
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import MNIST
from torchvision.utils import make_grid, save_image
from tqdm import tqdm


def make_group_norm(channels: int) -> nn.GroupNorm:
    """Choose a GroupNorm group count that divides the channel count.

    BatchNorm can be awkward in generative models because sampling often uses a
    different batch shape than training and because batch statistics inject
    sample-to-sample coupling. GroupNorm is per-example and therefore behaves the
    same way during training and sampling.
    """
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Embed continuous normalized diffusion time with Fourier features.

    Passing a raw scalar timestep into a neural network works, but it gives the
    model a very weak representation of time. Sinusoidal features make it easier
    for small MLPs to represent smooth high-frequency changes across noise
    levels. This is the same broad idea used in transformer positional
    embeddings and many diffusion U-Nets.
    """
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


class ConvBlock(nn.Module):
    """Small residual convolution block used by the first-stage autoencoder.

    The residual skip is mostly a stability trick: the block can refine features
    without needing to relearn an identity mapping. The division by sqrt(2)
    keeps activation scale roughly stable after adding two paths.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            make_group_norm(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1),
            make_group_norm(out_channels),
            nn.SiLU(),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.skip(x) + self.net(x)) / 1.41421356237


class AutoencoderKL(nn.Module):
    """A tiny VAE-style first stage for latent diffusion.

    "KL" here means the encoder predicts a diagonal Gaussian q(z|x), represented
    by mean and log-variance. During autoencoder training we sample from that
    Gaussian using the reparameterization trick and add a small KL penalty toward
    N(0, I). During diffusion training we use the posterior mean, not a random
    sample, so the diffusion model sees a stable latent target for each image.

    For MNIST, 1x28x28 pixels become 4x7x7 latents. This is only a 4x
    compression in scalar count, but it preserves spatial structure. Keeping a
    spatial latent is the key architectural lesson: the diffusion U-Net can
    still use convolutions, skip connections, and local neighborhoods.
    """

    def __init__(
        self,
        image_channels: int = 1,
        latent_channels: int = 4,
        latent_size: int = 7,
        hidden_channels: int = 32,
    ) -> None:
        super().__init__()
        self.image_channels = image_channels
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.hidden_channels = hidden_channels

        self.encoder = nn.Sequential(
            # Two stride-2 convolutions map 28 -> 14 -> 7. This mirrors the
            # "compress first, diffuse later" design of latent diffusion while
            # staying small enough for a classroom MNIST example.
            nn.Conv2d(image_channels, hidden_channels, 3, 2, 1),
            make_group_norm(hidden_channels),
            nn.SiLU(),
            ConvBlock(hidden_channels, hidden_channels),
            nn.Conv2d(hidden_channels, 2 * hidden_channels, 3, 2, 1),
            make_group_norm(2 * hidden_channels),
            nn.SiLU(),
            ConvBlock(2 * hidden_channels, 2 * hidden_channels),
        )
        # The encoder does not output a single latent tensor directly. It
        # outputs Gaussian parameters so the autoencoder has a smooth, sampled
        # latent space rather than an arbitrary deterministic codebook.
        self.to_mu = nn.Conv2d(2 * hidden_channels, latent_channels, 3, 1, 1)
        self.to_logvar = nn.Conv2d(2 * hidden_channels, latent_channels, 3, 1, 1)

        self.decoder_in = nn.Sequential(
            nn.Conv2d(latent_channels, 2 * hidden_channels, 3, 1, 1),
            make_group_norm(2 * hidden_channels),
            nn.SiLU(),
            ConvBlock(2 * hidden_channels, 2 * hidden_channels),
        )
        self.decoder_mid = ConvBlock(2 * hidden_channels, hidden_channels)
        self.decoder_out = nn.Sequential(
            ConvBlock(hidden_channels, hidden_channels),
            nn.Conv2d(hidden_channels, image_channels, 3, 1, 1),
            # MNIST tensors from transforms.ToTensor() lie in [0, 1], so the
            # decoder predicts pixels in the same range.
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        # The default architecture naturally produces 7x7 latents from 28x28
        # inputs. The adaptive pooling keeps the class usable if latent_size is
        # changed from the CLI.
        if h.shape[-2:] != (self.latent_size, self.latent_size):
            h = F.adaptive_avg_pool2d(h, (self.latent_size, self.latent_size))
        return self.to_mu(h), self.to_logvar(h).clamp(-12.0, 12.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # Reparameterization writes z = mu + sigma * eps. Gradients can flow
        # through mu and sigma because eps is the only random part.
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder_in(z)
        # Nearest-neighbor upsampling plus convolution is intentionally simple
        # and dependency-free. It is less fancy than a production decoder, but
        # the pedagogical point is clear: latents become images only after the
        # diffusion model has finished sampling.
        h = F.interpolate(h, size=(14, 14), mode="nearest")
        h = self.decoder_mid(h)
        h = F.interpolate(h, size=(28, 28), mode="nearest")
        return self.decoder_out(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar


class FiLMResidualBlock(nn.Module):
    """Residual convolution block modulated by time/class conditioning.

    FiLM means Feature-wise Linear Modulation: a conditioning vector predicts a
    per-channel scale and shift. In diffusion, the same noisy latent means very
    different things at early and late timesteps, so injecting the timestep into
    every residual block is more expressive than only appending it once.
    """

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int) -> None:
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
        # cond contains both diffusion time and class information. Scale/shift
        # is a compact substitute for cross-attention in this label-conditioned
        # MNIST model.
        scale, shift = self.cond_proj(cond).view(x.shape[0], -1, 1, 1).chunk(2, dim=1)
        h = self.act(h * (1.0 + scale) + shift)
        return (self.skip(x) + h) / 1.41421356237


class LatentDown(nn.Module):
    """One U-Net encoder step in latent space.

    Even though the latent is only 7x7, preserving a U-Net shape is useful
    pedagogically: down blocks gather context, up blocks recover local detail,
    and skip connections keep fine spatial information available.
    """

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int) -> None:
        super().__init__()
        self.block = FiLMResidualBlock(in_channels, out_channels, cond_dim)
        self.down = nn.Conv2d(out_channels, out_channels, 3, 2, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.down(self.block(x, cond))


class LatentUp(nn.Module):
    """One U-Net decoder step with a skip connection from the matching encoder."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        cond_dim: int,
    ) -> None:
        super().__init__()
        self.block = FiLMResidualBlock(in_channels + skip_channels, out_channels, cond_dim)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.block(torch.cat((x, skip), dim=1), cond)


class LatentContextUnet(nn.Module):
    """Epsilon-prediction U-Net operating on latents, not pixels.

    The network predicts the noise epsilon added to a clean latent z_0 at a
    sampled diffusion time. Predicting epsilon is the classic DDPM training
    target and works unchanged in latent space: the only difference is that
    z_0 is an autoencoder code instead of an image tensor.
    """

    def __init__(
        self,
        in_channels: int = 4,
        n_feat: int = 64,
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

        # Time and class embeddings are added to form one conditioning vector.
        # Stable Diffusion would use text tokens and cross-attention; for MNIST a
        # learned digit embedding is enough to demonstrate conditional guidance.
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        # The extra embedding at index n_classes is the learned "null" class
        # used for classifier-free guidance.
        self.class_embed = nn.Embedding(n_classes + 1, self.cond_dim)

        self.init = FiLMResidualBlock(in_channels, n_feat, self.cond_dim)
        self.down1 = LatentDown(n_feat, n_feat, self.cond_dim)
        self.down2 = LatentDown(n_feat, 2 * n_feat, self.cond_dim)
        self.mid = FiLMResidualBlock(2 * n_feat, 2 * n_feat, self.cond_dim)
        self.up1 = LatentUp(2 * n_feat, n_feat, n_feat, self.cond_dim)
        self.up2 = LatentUp(n_feat, n_feat, n_feat, self.cond_dim)
        self.out = nn.Sequential(
            make_group_norm(n_feat),
            nn.SiLU(),
            nn.Conv2d(n_feat, in_channels, 3, 1, 1),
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
        # context_mask == 1 means "pretend no label was given". Training drops
        # labels randomly so the same model learns both conditional and
        # unconditional predictions.
        class_labels = torch.where(context_mask.bool(), null_labels, c)
        cond = t_emb + self.class_embed(class_labels)

        x0 = self.init(x, cond)
        d1 = self.down1(x0, cond)
        d2 = self.down2(d1, cond)
        h = self.mid(d2, cond)
        h = self.up1(h, d1, cond)
        h = self.up2(h, x0, cond)
        return self.out(h)


def diffusion_schedules(beta1: float, beta2: float, timesteps: int) -> dict[str, torch.Tensor]:
    """Precompute the scalar DDPM/DDIM noise schedule.

    alpha_bar_t is the cumulative product of (1 - beta_t). It tells us how much
    clean signal remains after t noising steps. The same schedule is used during
    training to create z_t and during DDIM sampling to move from z_t to z_s.
    """
    if not beta1 < beta2 < 1.0:
        raise ValueError("Expected beta1 < beta2 < 1.0.")
    beta_t = (beta2 - beta1) * torch.arange(0, timesteps + 1, dtype=torch.float32) / timesteps + beta1
    alpha_t = 1.0 - beta_t
    alphabar_t = torch.cumsum(torch.log(alpha_t), dim=0).exp()
    return {
        "alpha_t": alpha_t,
        "alphabar_t": alphabar_t,
        "sqrtab": torch.sqrt(alphabar_t),
        "sqrtmab": torch.sqrt(1.0 - alphabar_t),
    }


class LatentDDIM(nn.Module):
    """DDPM training objective with a DDIM latent-space sampler.

    DDIM does not require a new training loss. We still train the neural net to
    predict epsilon in the forward noising equation

        z_t = sqrt(alpha_bar_t) z_0 + sqrt(1 - alpha_bar_t) epsilon.

    The difference is at sampling time: instead of taking every stochastic DDPM
    reverse step, DDIM can jump across a shorter list of timesteps. eta=0 makes
    those jumps deterministic; eta>0 reintroduces controlled noise.
    """

    def __init__(
        self,
        nn_model: nn.Module,
        betas: Tuple[float, float],
        timesteps: int,
        device: torch.device | str,
        drop_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.nn_model = nn_model.to(self.device)
        self.timesteps = timesteps
        self.drop_prob = drop_prob
        self.loss_mse = nn.MSELoss()
        # Buffers move with the module between CPU/CUDA/MPS and are saved in the
        # state dict, but they are not trainable parameters.
        for key, value in diffusion_schedules(betas[0], betas[1], timesteps).items():
            self.register_buffer(key, value)

    def forward(self, z0: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Randomly noise clean standardized latents and predict the noise."""
        batch_size = z0.shape[0]
        t = torch.randint(1, self.timesteps + 1, (batch_size,), device=self.device)
        noise = torch.randn_like(z0)
        z_t = (
            self.sqrtab[t, None, None, None] * z0
            + self.sqrtmab[t, None, None, None] * noise
        )
        # Classifier-free guidance is trained by randomly hiding the label. The
        # denoiser then learns two related functions: epsilon(z_t, t, class) and
        # epsilon(z_t, t, null).
        context_mask = torch.bernoulli(
            torch.full_like(c, self.drop_prob, dtype=torch.float32)
        ).to(self.device)
        pred_noise = self.nn_model(z_t, c, t.float() / self.timesteps, context_mask)
        return self.loss_mse(pred_noise, noise)

    @torch.no_grad()
    def guided_noise(
        self,
        z: torch.Tensor,
        c: torch.Tensor,
        t_value: float,
        guide_w: float,
    ) -> torch.Tensor:
        n_sample = z.shape[0]
        t = torch.full((n_sample,), t_value, device=self.device)
        context_mask = torch.zeros_like(c, dtype=torch.float32, device=self.device)

        # One forward pass computes both conditional and unconditional epsilons.
        # The guidance formula extrapolates away from the unconditional
        # prediction: higher guide_w makes samples more class-specific, but too
        # high a value can reduce diversity or create artifacts.
        z_double = z.repeat(2, 1, 1, 1)
        c_double = c.repeat(2)
        t_double = t.repeat(2)
        context_mask = context_mask.repeat(2)
        context_mask[n_sample:] = 1.0

        eps = self.nn_model(z_double, c_double, t_double, context_mask)
        eps_cond = eps[:n_sample]
        eps_uncond = eps[n_sample:]
        return (1.0 + guide_w) * eps_cond - guide_w * eps_uncond

    @torch.no_grad()
    def sample(
        self,
        n_sample: int,
        size: Tuple[int, int, int],
        device: torch.device | str | None = None,
        guide_w: float = 0.0,
        eta: float = 0.0,
        sample_steps: int = 50,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        sample_device = self.device if device is None else torch.device(device)
        if sample_device != self.device:
            self.to(sample_device)
            self.device = sample_device

        if sample_steps < 1:
            raise ValueError("sample_steps must be at least 1.")
        if eta < 0.0:
            raise ValueError("eta must be non-negative.")

        self.eval()
        sample_steps = min(sample_steps, self.timesteps)
        # Sampling starts from a standard normal latent because the standardized
        # training latents were shaped to be roughly zero mean and unit variance.
        z = torch.randn(n_sample, *size, device=self.device)
        c = torch.arange(0, self.nn_model.n_classes, device=self.device)
        c = c.repeat((n_sample + c.shape[0] - 1) // c.shape[0])[:n_sample]
        timesteps = torch.linspace(self.timesteps, 0, sample_steps + 1, device=self.device).long()
        store_every = max(1, sample_steps // 20)
        z_store: List[np.ndarray] = [z.detach().cpu().numpy()]

        for step_idx in range(sample_steps):
            i = int(timesteps[step_idx].item())
            i_prev = int(timesteps[step_idx + 1].item())
            print(f"sampling latent timestep {i}", end="\r")

            eps = self.guided_noise(z, c, i / self.timesteps, guide_w)
            alpha_bar = self.alphabar_t[i]
            alpha_bar_prev = (
                torch.ones_like(alpha_bar)
                if i_prev == 0
                else self.alphabar_t[i_prev]
            )
            # Reconstruct the model's estimate of the original clean latent.
            # DDIM then combines that estimate with a direction pointing toward
            # the next noise level.
            pred_z0 = (z - torch.sqrt(1.0 - alpha_bar) * eps) / torch.sqrt(alpha_bar)

            if eta > 0.0 and i_prev > 0:
                # eta=0 gives deterministic DDIM. eta=1 is closer in spirit to
                # DDPM-style stochastic sampling, though this sampler can also
                # use intermediate values.
                sigma_t = eta * torch.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar))
                sigma_t = sigma_t * torch.sqrt(1.0 - alpha_bar / alpha_bar_prev)
                sample_noise = torch.randn_like(z)
            else:
                sigma_t = torch.zeros_like(alpha_bar)
                sample_noise = torch.zeros_like(z)

            pred_dir = torch.sqrt(
                torch.clamp(1.0 - alpha_bar_prev - sigma_t**2, min=0.0)
            ) * eps
            z = torch.sqrt(alpha_bar_prev) * pred_z0 + pred_dir + sigma_t * sample_noise

            if (step_idx + 1) % store_every == 0 or i_prev == 0:
                z_store.append(z.detach().cpu().numpy())

        print()
        return z, np.array(z_store)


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


def initialize_autoencoder(
    device: torch.device | str,
    latent_channels: int = 4,
    latent_size: int = 7,
    hidden_channels: int = 32,
) -> AutoencoderKL:
    autoencoder = AutoencoderKL(
        latent_channels=latent_channels,
        latent_size=latent_size,
        hidden_channels=hidden_channels,
    )
    return autoencoder.to(torch.device(device))


def initialize_latent_ddim(
    device: torch.device | str,
    latent_channels: int = 4,
    n_feat: int = 64,
    n_classes: int = 10,
    timesteps: int = 400,
    time_dim: int = 64,
    cond_dim: int | None = None,
    drop_prob: float = 0.1,
) -> LatentDDIM:
    device = torch.device(device)
    model = LatentDDIM(
        nn_model=LatentContextUnet(
            in_channels=latent_channels,
            n_feat=n_feat,
            n_classes=n_classes,
            time_dim=time_dim,
            cond_dim=cond_dim,
        ),
        betas=(1e-4, 0.02),
        timesteps=timesteps,
        device=device,
        drop_prob=drop_prob,
    )
    return model.to(device)


def parse_guide_weights(raw: str | Iterable[float]) -> List[float]:
    if isinstance(raw, str):
        weights = [float(value.strip()) for value in raw.split(",") if value.strip()]
    else:
        weights = [float(value) for value in raw]
    if not weights:
        raise argparse.ArgumentTypeError("Expected at least one guidance weight.")
    return weights


def make_mnist_loader(
    data_dir: Path,
    batch_size: int,
    n_classes: int,
    shuffle: bool,
) -> DataLoader:
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = MNIST(data_dir, train=True, download=True, transform=transform)
    if n_classes < 10:
        keep_indices = [
            idx
            for idx, label in enumerate(dataset.targets)
            if int(label) < n_classes
        ]
        dataset = Subset(dataset, keep_indices)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def autoencoder_loss(
    recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruction teaches visual fidelity; KL regularizes latent geometry."""
    recon_loss = F.mse_loss(recon, x)
    # This is the closed-form KL divergence from q(z|x)=N(mu, sigma^2) to
    # p(z)=N(0, I), averaged over pixels/channels/batch. The small default
    # kl_weight keeps MNIST reconstructions sharp while nudging the latent space
    # toward a diffusion-friendly Gaussian shape.
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_weight * kl_loss, recon_loss, kl_loss


@torch.no_grad()
def estimate_latent_stats(
    autoencoder: AutoencoderKL,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Estimate per-channel latent normalization constants.

    Production latent diffusion often multiplies latents by a fixed scaling
    factor. Here we compute a transparent per-channel mean/std instead. The
    diffusion model then sees latents on a scale similar to the unit Gaussian it
    samples from, which makes the noise schedule meaningful.
    """
    autoencoder.eval()
    latent_sum = None
    latent_sq_sum = None
    n_items = 0

    for x, _ in tqdm(dataloader, desc="estimating latent stats"):
        x = x.to(device)
        mu, _ = autoencoder.encode(x)
        # Statistics are per latent channel and shared across spatial positions.
        # This keeps the normalization simple and compatible with convolutional
        # sampling from N(0, I).
        reduce_dims = (0, 2, 3)
        batch_sum = mu.sum(dim=reduce_dims)
        batch_sq_sum = (mu * mu).sum(dim=reduce_dims)
        count = mu.shape[0] * mu.shape[2] * mu.shape[3]
        latent_sum = batch_sum if latent_sum is None else latent_sum + batch_sum
        latent_sq_sum = batch_sq_sum if latent_sq_sum is None else latent_sq_sum + batch_sq_sum
        n_items += count

    mean = latent_sum / n_items
    variance = latent_sq_sum / n_items - mean.pow(2)
    std = torch.sqrt(variance.clamp_min(1e-6))
    return mean.view(1, -1, 1, 1), std.view(1, -1, 1, 1)


def train_autoencoder(
    device: torch.device,
    epochs: int,
    batch_size: int,
    steps: int | None,
    latent_channels: int,
    latent_size: int,
    hidden_channels: int,
    lr: float,
    kl_weight: float,
    n_classes: int,
    out_dir: Path,
    data_dir: Path,
    save_model: bool,
) -> Tuple[AutoencoderKL, torch.Tensor, torch.Tensor]:
    """Train the first stage and return the frozen-stage normalization stats."""
    autoencoder = initialize_autoencoder(
        device=device,
        latent_channels=latent_channels,
        latent_size=latent_size,
        hidden_channels=hidden_channels,
    )
    dataloader = make_mnist_loader(data_dir, batch_size, n_classes, shuffle=True)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=lr)
    global_step = 0

    for epoch in range(epochs):
        autoencoder.train()
        loss_ema = None
        pbar = tqdm(dataloader, desc=f"autoencoder epoch {epoch}")

        for x, _ in pbar:
            if steps is not None and global_step >= steps:
                break
            x = x.to(device)
            optimizer.zero_grad()
            # The VAE sample is used only while training the first stage. Later,
            # diffusion trains on mu to avoid adding encoder sampling noise on
            # top of the diffusion noise.
            recon, mu, logvar = autoencoder(x)
            loss, recon_loss, kl_loss = autoencoder_loss(recon, x, mu, logvar, kl_weight)
            loss.backward()
            optimizer.step()

            value = loss.item()
            loss_ema = value if loss_ema is None else 0.95 * loss_ema + 0.05 * value
            pbar.set_postfix(
                loss=f"{loss_ema:.4f}",
                recon=f"{recon_loss.item():.4f}",
                kl=f"{kl_loss.item():.4f}",
            )
            global_step += 1

        if steps is not None and global_step >= steps:
            break

    # Estimate stats over the dataset after training, not online during training,
    # so the diffusion stage receives one fixed coordinate system.
    stats_loader = make_mnist_loader(data_dir, max(batch_size, 512), n_classes, shuffle=False)
    latent_mean, latent_std = estimate_latent_stats(autoencoder, stats_loader, device)
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        # Save reconstructions before diffusion training. If generated samples
        # look bad later, this file helps separate "bad autoencoder" from "bad
        # latent denoiser".
        x, _ = next(iter(stats_loader))
        x = x[: min(16, x.shape[0])].to(device)
        recon, _, _ = autoencoder(x)
        grid = make_grid(torch.cat([x, recon.clamp(0.0, 1.0)]), nrow=x.shape[0])
        save_image(grid, out_dir / "autoencoder_recon.png")

    if save_model:
        checkpoint = out_dir / f"autoencoder_mnist_{latent_channels}x{latent_size}x{latent_size}.pth"
        torch.save(
            {
                "model_state_dict": autoencoder.state_dict(),
                "latent_mean": latent_mean.detach().cpu(),
                "latent_std": latent_std.detach().cpu(),
                "config": {
                    "latent_channels": latent_channels,
                    "latent_size": latent_size,
                    "hidden_channels": hidden_channels,
                    "n_classes": n_classes,
                    "kl_weight": kl_weight,
                },
            },
            checkpoint,
        )
        print(f"saved autoencoder at {checkpoint}")

    return autoencoder, latent_mean.to(device), latent_std.to(device)


def load_autoencoder_checkpoint(
    path: Path,
    device: torch.device,
    latent_channels: int,
    latent_size: int,
    hidden_channels: int,
    n_classes: int,
) -> Tuple[AutoencoderKL, torch.Tensor, torch.Tensor]:
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config", {})
    # Latent checkpoints are only meaningful with the same first-stage shape and
    # normalization. Fail early if the CLI asks for incompatible dimensions.
    expected = {
        "latent_channels": latent_channels,
        "latent_size": latent_size,
        "hidden_channels": hidden_channels,
        "n_classes": n_classes,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"Autoencoder checkpoint {path} has {key}={config.get(key)!r}, expected {value!r}."
            )
    autoencoder = initialize_autoencoder(device, latent_channels, latent_size, hidden_channels)
    autoencoder.load_state_dict(checkpoint["model_state_dict"])
    latent_mean = checkpoint["latent_mean"].to(device)
    latent_std = checkpoint["latent_std"].to(device).clamp_min(1e-6)
    print(f"loaded autoencoder from {path}")
    return autoencoder, latent_mean, latent_std


def freeze_module(module: nn.Module) -> None:
    """Freeze the first stage so diffusion cannot move the latent coordinate system."""
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def standardize_latents(
    z: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
) -> torch.Tensor:
    """Map encoder latents into the coordinate system used by DDIM."""
    return (z - latent_mean.to(z.device)) / latent_std.to(z.device).clamp_min(1e-6)


def unstandardize_latents(
    z: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
) -> torch.Tensor:
    """Undo standardization before passing latents to the autoencoder decoder."""
    return z * latent_std.to(z.device).clamp_min(1e-6) + latent_mean.to(z.device)


@torch.no_grad()
def decode_standardized_latents(
    autoencoder: AutoencoderKL,
    z: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
) -> torch.Tensor:
    """Decode generated standardized latents back into image space."""
    return autoencoder.decode(unstandardize_latents(z, latent_mean, latent_std)).clamp(0.0, 1.0)


@torch.no_grad()
def decode_latent_store(
    autoencoder: AutoencoderKL,
    z_store: np.ndarray,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Decode a stored latent trajectory for visualization.

    The denoising trajectory lives in latent space, which is not directly
    human-readable. Decoding every stored frame lets the GIF show the familiar
    pixel-space interpretation of the latent path.
    """
    frames = []
    for frame in z_store:
        z = torch.from_numpy(frame).to(device=device, dtype=latent_mean.dtype)
        decoded = decode_standardized_latents(autoencoder, z, latent_mean, latent_std)
        frames.append(decoded.detach().cpu().numpy())
    return np.array(frames)


def save_gif(
    image_store: np.ndarray,
    out_path: Path,
    n_classes: int,
) -> None:
    """Save a grid animation of decoded DDIM states."""
    n_sample = image_store.shape[1]
    rows = max(1, n_sample // n_classes)
    fig, axes = plt.subplots(rows, n_classes, sharex=True, sharey=True, figsize=(8, 3))
    axes_array = np.asarray(axes).reshape(rows, n_classes)

    def animate(frame_idx: int) -> list:
        plots = []
        for row in range(rows):
            for col in range(n_classes):
                sample_idx = row * n_classes + col
                ax = axes_array[row, col]
                ax.clear()
                ax.set_xticks([])
                ax.set_yticks([])
                if sample_idx < n_sample:
                    plots.append(ax.imshow(image_store[frame_idx, sample_idx, 0], cmap="gray", vmin=0.0, vmax=1.0))
        return plots

    animation = FuncAnimation(
        fig,
        animate,
        frames=image_store.shape[0],
        interval=200,
        blit=False,
        repeat=True,
    )
    animation.save(out_path, dpi=100, writer=PillowWriter(fps=5))
    plt.close(fig)
    print(f"saved latent trajectory gif at {out_path}")


@torch.no_grad()
def save_samples(
    model: LatentDDIM,
    autoencoder: AutoencoderKL,
    images: torch.Tensor,
    labels: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    out_dir: Path,
    epoch: int,
    guide_weights: Iterable[float],
    n_classes: int,
    n_sample: int,
    latent_channels: int,
    latent_size: int,
    sample_steps: int,
    eta: float,
    save_gif_flag: bool,
) -> None:
    """Generate, decode, and save class-ordered sample grids."""
    model.eval()
    autoencoder.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    latent_shape = (latent_channels, latent_size, latent_size)

    for guide_w in guide_weights:
        z_gen, z_store = model.sample(
            n_sample=n_sample,
            size=latent_shape,
            guide_w=guide_w,
            eta=eta,
            sample_steps=sample_steps,
        )
        x_gen = decode_standardized_latents(autoencoder, z_gen, latent_mean, latent_std)

        x_real = torch.empty_like(x_gen)
        # Append real images below generated images in the same class order. This
        # gives a quick visual sanity check of class conditioning and scale.
        for digit in range(n_classes):
            class_indices = (labels == digit).nonzero(as_tuple=False).flatten()
            for row in range(max(1, n_sample // n_classes)):
                target_idx = digit + row * n_classes
                if target_idx >= n_sample:
                    continue
                source_idx = class_indices[row % len(class_indices)] if len(class_indices) else 0
                x_real[target_idx] = images[source_idx]

        grid = make_grid(torch.cat([x_gen, x_real.clamp(0.0, 1.0)]), nrow=n_classes)
        output = out_dir / f"latent_ddim_ep{epoch}_w{guide_w}.png"
        save_image(grid, output)
        print(f"saved image at {output}")

        if save_gif_flag:
            image_store = decode_latent_store(
                autoencoder=autoencoder,
                z_store=z_store,
                latent_mean=latent_mean,
                latent_std=latent_std,
                device=model.device,
            )
            save_gif(image_store, out_dir / f"latent_ddim_ep{epoch}_w{guide_w}.gif", n_classes)


def train_latent_ddim(
    device: torch.device,
    autoencoder: AutoencoderKL,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    epochs: int,
    batch_size: int,
    steps: int | None,
    sample_steps: int,
    timesteps: int,
    eta: float,
    n_classes: int,
    latent_channels: int,
    latent_size: int,
    n_feat: int,
    time_dim: int,
    cond_dim: int | None,
    lr: float,
    guide_weights: List[float],
    out_dir: Path,
    data_dir: Path,
    save_model: bool,
    save_gif_flag: bool,
) -> LatentDDIM:
    """Train the DDIM denoiser on frozen, standardized autoencoder latents."""
    model = initialize_latent_ddim(
        device=device,
        latent_channels=latent_channels,
        n_feat=n_feat,
        n_classes=n_classes,
        timesteps=timesteps,
        time_dim=time_dim,
        cond_dim=cond_dim,
    )
    dataloader = make_mnist_loader(data_dir, batch_size, n_classes, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_sample = 4 * n_classes
    global_step = 0
    # This line is what makes the script a two-stage latent diffusion model
    # rather than a jointly trained autoencoder-plus-denoiser.
    freeze_module(autoencoder)

    for epoch in range(epochs):
        model.train()
        loss_ema = None
        last_images = None
        last_labels = None
        pbar = tqdm(dataloader, desc=f"latent DDIM epoch {epoch}")

        for x, c in pbar:
            if steps is not None and global_step >= steps:
                break
            x = x.to(device)
            c = c.to(device)
            with torch.no_grad():
                # Use the posterior mean as z_0. The diffusion process itself
                # supplies the noise, so adding VAE sampling noise here would
                # make the denoising target less clean.
                z_mu, _ = autoencoder.encode(x)
                z = standardize_latents(z_mu, latent_mean, latent_std)

            optimizer.zero_grad()
            loss = model(z, c)
            loss.backward()
            optimizer.step()

            value = loss.item()
            loss_ema = value if loss_ema is None else 0.95 * loss_ema + 0.05 * value
            pbar.set_postfix(loss=f"{loss_ema:.4f}")
            last_images = x
            last_labels = c
            global_step += 1

        if last_images is None or last_labels is None:
            last_images, last_labels = next(iter(dataloader))
            last_images = last_images.to(device)
            last_labels = last_labels.to(device)

        save_samples(
            model=model,
            autoencoder=autoencoder,
            images=last_images,
            labels=last_labels,
            latent_mean=latent_mean,
            latent_std=latent_std,
            out_dir=out_dir,
            epoch=epoch,
            guide_weights=guide_weights,
            n_classes=n_classes,
            n_sample=n_sample,
            latent_channels=latent_channels,
            latent_size=latent_size,
            sample_steps=sample_steps,
            eta=eta,
            save_gif_flag=save_gif_flag,
        )

        if steps is not None and global_step >= steps:
            break

    if save_model:
        out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = out_dir / "latent_ddim_mnist.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": {
                    "latent_channels": latent_channels,
                    "latent_size": latent_size,
                    "n_classes": n_classes,
                    "n_feat": n_feat,
                    "time_dim": time_dim,
                    "cond_dim": time_dim if cond_dim is None else cond_dim,
                    "timesteps": timesteps,
                    "drop_prob": model.drop_prob,
                },
            },
            checkpoint,
        )
        print(f"saved latent DDIM at {checkpoint}")

    return model


def load_diffusion_checkpoint(
    path: Path,
    device: torch.device,
    latent_channels: int,
    latent_size: int,
    n_classes: int,
    n_feat: int,
    time_dim: int,
    cond_dim: int | None,
    timesteps: int,
) -> LatentDDIM:
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config", {})
    # Diffusion checkpoints depend on the latent tensor shape and conditioning
    # vocabulary. A 4x7x7 denoiser cannot be reused for 8x7x7 latents, and a
    # 10-class embedding table cannot silently become a 5-class table.
    expected = {
        "latent_channels": latent_channels,
        "latent_size": latent_size,
        "n_classes": n_classes,
        "n_feat": n_feat,
        "time_dim": time_dim,
        "cond_dim": time_dim if cond_dim is None else cond_dim,
        "timesteps": timesteps,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"Latent DDIM checkpoint {path} has {key}={config.get(key)!r}, expected {value!r}."
            )
    model = initialize_latent_ddim(
        device=device,
        latent_channels=latent_channels,
        n_feat=n_feat,
        n_classes=n_classes,
        timesteps=timesteps,
        time_dim=time_dim,
        cond_dim=cond_dim,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"loaded latent DDIM from {path}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an MNIST latent-space DDIM with a frozen first-stage autoencoder.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--n-classes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--latent-channels", type=int, default=4)
    parser.add_argument("--latent-size", type=int, default=7)
    # Capacity knobs are intentionally exposed: increasing these can improve
    # reconstructions or samples, but the defaults keep the demonstration small.
    parser.add_argument("--ae-hidden-channels", type=int, default=32)
    parser.add_argument("--ae-epochs", type=int, default=10)
    parser.add_argument("--ddim-epochs", type=int, default=20)
    parser.add_argument("--ae-steps", type=int, default=None)
    parser.add_argument("--ddim-steps", type=int, default=None)
    parser.add_argument("--timesteps", type=int, default=400)
    parser.add_argument("--sample-steps", type=int, default=50)
    # eta=0 is deterministic DDIM and is useful for repeatable demonstrations.
    # Nonzero eta makes the sampler stochastic.
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--guide-weights", type=parse_guide_weights, default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--n-feat", type=int, default=64)
    parser.add_argument("--time-dim", type=int, default=64)
    parser.add_argument("--cond-dim", type=int, default=None)
    parser.add_argument("--ae-lr", type=float, default=1e-3)
    parser.add_argument("--ddim-lr", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--out-dir", type=Path, default=Path("data/latent_ddim"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--save-gif", action="store_true")
    parser.add_argument("--load-autoencoder", type=Path, default=None)
    parser.add_argument("--load-diffusion", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_classes < 1 or args.n_classes > 10:
        raise ValueError("--n-classes must be in [1, 10] for MNIST.")
    if args.latent_channels < 1:
        raise ValueError("--latent-channels must be positive.")
    if args.latent_size < 1:
        raise ValueError("--latent-size must be positive.")

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    if args.load_autoencoder is not None:
        autoencoder, latent_mean, latent_std = load_autoencoder_checkpoint(
            path=args.load_autoencoder,
            device=device,
            latent_channels=args.latent_channels,
            latent_size=args.latent_size,
            hidden_channels=args.ae_hidden_channels,
            n_classes=args.n_classes,
        )
    else:
        autoencoder, latent_mean, latent_std = train_autoencoder(
            device=device,
            epochs=args.ae_epochs,
            batch_size=args.batch_size,
            steps=args.ae_steps,
            latent_channels=args.latent_channels,
            latent_size=args.latent_size,
            hidden_channels=args.ae_hidden_channels,
            lr=args.ae_lr,
            kl_weight=args.kl_weight,
            n_classes=args.n_classes,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            save_model=args.save_model,
        )

    if args.load_diffusion is not None:
        model = load_diffusion_checkpoint(
            path=args.load_diffusion,
            device=device,
            latent_channels=args.latent_channels,
            latent_size=args.latent_size,
            n_classes=args.n_classes,
            n_feat=args.n_feat,
            time_dim=args.time_dim,
            cond_dim=args.cond_dim,
            timesteps=args.timesteps,
        )
        loader = make_mnist_loader(args.data_dir, args.batch_size, args.n_classes, shuffle=True)
        x, c = next(iter(loader))
        save_samples(
            model=model,
            autoencoder=autoencoder,
            images=x.to(device),
            labels=c.to(device),
            latent_mean=latent_mean,
            latent_std=latent_std,
            out_dir=args.out_dir,
            epoch=0,
            guide_weights=args.guide_weights,
            n_classes=args.n_classes,
            n_sample=4 * args.n_classes,
            latent_channels=args.latent_channels,
            latent_size=args.latent_size,
            sample_steps=args.sample_steps,
            eta=args.eta,
            save_gif_flag=args.save_gif,
        )
    else:
        train_latent_ddim(
            device=device,
            autoencoder=autoencoder,
            latent_mean=latent_mean,
            latent_std=latent_std,
            epochs=args.ddim_epochs,
            batch_size=args.batch_size,
            steps=args.ddim_steps,
            sample_steps=args.sample_steps,
            timesteps=args.timesteps,
            eta=args.eta,
            n_classes=args.n_classes,
            latent_channels=args.latent_channels,
            latent_size=args.latent_size,
            n_feat=args.n_feat,
            time_dim=args.time_dim,
            cond_dim=args.cond_dim,
            lr=args.ddim_lr,
            guide_weights=args.guide_weights,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            save_model=args.save_model,
            save_gif_flag=args.save_gif,
        )


if __name__ == "__main__":
    main()
