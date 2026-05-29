# %%
# Based on https://github.com/rosinality/glow-pytorch
"""
Minimal Glow implementation for pedagogical use.

Main paper:
    Kingma and Dhariwal, "Glow: Generative Flow with Invertible 1x1
    Convolutions", NeurIPS 2018. https://arxiv.org/abs/1807.03039

Background references:
    Dinh et al., "NICE: Non-linear Independent Components Estimation",
    ICLR Workshop 2015. https://arxiv.org/abs/1410.8516

    Dinh et al., "Density estimation using Real NVP", ICLR 2017.
    https://arxiv.org/abs/1605.08803

    Theis et al., "A note on the evaluation of generative models",
    ICLR 2016. https://arxiv.org/abs/1511.01844

Glow is a normalizing flow: it learns an invertible map f from images x to
latent variables z. Exact log likelihood follows from the change-of-variables
formula,

    log p_X(x) = log p_Z(f(x)) + log |det df/dx|.

The important engineering constraint is that every transformation must be
invertible and must have a tractable log-determinant.
"""

# %%
import torch
from torch import nn
from torch import optim
from torch.nn import functional as F
from math import log, pi, exp
from tqdm import tqdm
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from scipy import linalg as la
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datetime import datetime

# %%
logabs = lambda x: torch.log(torch.abs(x))

class ActNorm(nn.Module):
    """Activation normalization from Glow, Section 3.1.

    ActNorm is an invertible per-channel affine transform

        y = scale * (x + loc).

    Unlike BatchNorm, it does not depend on batch statistics after
    initialization. Glow initializes loc/scale from the first minibatch so each
    channel starts with approximately zero mean and unit variance. This is
    useful when training with small batches, where BatchNorm would inject noisy
    batch-dependent behavior.
    """

    def __init__(self, in_channel, logdet=True):
        super().__init__()

        # Broadcastable parameters: one shift and scale per channel.
        self.loc = nn.Parameter(torch.zeros(1, in_channel, 1, 1))
        self.scale = nn.Parameter(torch.ones(1, in_channel, 1, 1))

        # Buffer, not parameter: it moves with the module across devices but is
        # not optimized. The first forward pass sets it to 1.
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))
        self.logdet = logdet

    def initialize(self, input):
        with torch.no_grad():
            # Compute per-channel statistics over batch and spatial locations.
            flatten = input.permute(1, 0, 2, 3).contiguous().view(input.shape[1], -1)
            mean = (
                flatten.mean(1)
                .unsqueeze(1)
                .unsqueeze(2)
                .unsqueeze(3)
                .permute(1, 0, 2, 3)
            )
            std = (
                flatten.std(1)
                .unsqueeze(1)
                .unsqueeze(2)
                .unsqueeze(3)
                .permute(1, 0, 2, 3)
            )

            self.loc.data.copy_(-mean)
            self.scale.data.copy_(1 / (std + 1e-6))

    def forward(self, input):
        _, _, height, width = input.shape

        if self.initialized.item() == 0:
            # Glow's data-dependent initialization: this first pass only fixes
            # a good starting normalization, then loc/scale become ordinary
            # learned parameters.
            self.initialize(input)
            self.initialized.fill_(1)

        log_abs = logabs(self.scale)

        # The Jacobian is diagonal: every pixel in a channel is multiplied by
        # the same scale. Thus log|det J| = H * W * sum_c log|scale_c|.
        logdet = height * width * torch.sum(log_abs)

        if self.logdet:
            return self.scale * (input + self.loc), logdet

        else:
            return self.scale * (input + self.loc)

    def reverse(self, output):
        # Exact inverse of y = scale * (x + loc).
        return output / self.scale - self.loc


class InvConv2d(nn.Module):
    """Invertible 1x1 convolution from Glow, Section 3.2.

    A 1x1 convolution mixes channels independently at every spatial location.
    Glow replaces fixed channel permutations from NICE/RealNVP with this learned
    invertible mixing matrix W, which lets later coupling layers see different
    channel combinations.
    """

    def __init__(self, in_channel):
        super().__init__()

        weight = torch.randn(in_channel, in_channel)
        # Orthogonal initialization guarantees an invertible starting matrix and
        # has determinant magnitude close to 1.
        q, _ = torch.qr(weight)
        weight = q.unsqueeze(2).unsqueeze(3)
        self.weight = nn.Parameter(weight)

    def forward(self, input):
        _, _, height, width = input.shape

        out = F.conv2d(input, self.weight)
        # The same channel-mixing matrix is applied at each of H*W positions, so
        # the image-level log determinant is H*W times log|det W|.
        logdet = (
            height * width * torch.slogdet(self.weight.squeeze().double())[1].float()
        )

        return out, logdet

    def reverse(self, output):
        # In generation we apply W^{-1} at every spatial location.
        return F.conv2d(
            output, self.weight.squeeze().inverse().unsqueeze(2).unsqueeze(3)
        )


class InvConv2dLU(nn.Module):
    """LU-parameterized invertible 1x1 convolution.

    Glow proposes an LU factorization so log|det W| is cheap: if
    W = P L U, then log|det W| is the sum of log absolute diagonal entries of U.
    This avoids an O(C^3) determinant calculation on every forward pass.
    """

    def __init__(self, in_channel):
        super().__init__()

        weight = np.random.randn(in_channel, in_channel)
        q, _ = la.qr(weight)
        # Store a permutation P, lower-triangular L, upper-triangular U, and the
        # signs/log-magnitudes of U's diagonal separately. The masks keep L and
        # U triangular during optimization.
        w_p, w_l, w_u = la.lu(q.astype(np.float32))
        w_s = np.diag(w_u)
        w_u = np.triu(w_u, 1)
        u_mask = np.triu(np.ones_like(w_u), 1)
        l_mask = u_mask.T

        w_p = torch.from_numpy(w_p)
        w_l = torch.from_numpy(w_l)
        w_s = torch.from_numpy(w_s)
        w_u = torch.from_numpy(w_u)

        self.register_buffer("w_p", w_p)
        self.register_buffer("u_mask", torch.from_numpy(u_mask))
        self.register_buffer("l_mask", torch.from_numpy(l_mask))
        self.register_buffer("s_sign", torch.sign(w_s))
        self.register_buffer("l_eye", torch.eye(l_mask.shape[0]))
        self.w_l = nn.Parameter(w_l)
        self.w_s = nn.Parameter(logabs(w_s))
        self.w_u = nn.Parameter(w_u)

    def forward(self, input):
        _, _, height, width = input.shape

        weight = self.calc_weight()

        out = F.conv2d(input, weight)
        # det(P) is +/-1 and det(L)=1 because L has unit diagonal, so only the
        # learned diagonal scale of U contributes to log|det W|.
        logdet = height * width * torch.sum(self.w_s)

        return out, logdet

    def calc_weight(self):
        # Recompose W from the constrained LU factors. The diagonal of U is
        # sign * exp(log_abs_scale), keeping it nonzero and therefore invertible.
        weight = (
            self.w_p
            @ (self.w_l * self.l_mask + self.l_eye)
            @ ((self.w_u * self.u_mask) + torch.diag(self.s_sign * torch.exp(self.w_s)))
        )

        return weight.unsqueeze(2).unsqueeze(3)

    def reverse(self, output):
        weight = self.calc_weight()

        return F.conv2d(output, weight.squeeze().inverse().unsqueeze(2).unsqueeze(3))


class ZeroConv2d(nn.Module):
    """Zero-initialized convolution used by Glow's coupling/prior networks.

    Glow initializes the last layer of small conditioner networks to zero so
    each flow step initially behaves close to the identity map. The learned
    `scale` parameter then lets the output magnitude grow gradually.
    """

    def __init__(self, in_channel, out_channel, padding=1):
        super().__init__()

        self.conv = nn.Conv2d(in_channel, out_channel, 3, padding=0)
        self.conv.weight.data.zero_()
        self.conv.bias.data.zero_()
        self.scale = nn.Parameter(torch.zeros(1, out_channel, 1, 1))

    def forward(self, input):
        # Padding with value 1 follows the reference implementation and gives
        # the convolution an explicit border signal.
        out = F.pad(input, [1, 1, 1, 1], value=1)
        out = self.conv(out)
        out = out * torch.exp(self.scale * 3)

        return out


class AffineCoupling(nn.Module):
    """Additive or affine coupling layer.

    Coupling layers come from NICE and RealNVP, then are used inside Glow. They
    keep exact inversion cheap by leaving half the channels unchanged and using
    those channels to predict a transform for the other half:

        b' = (b + t(a)) * s(a).

    The conditioner network itself can be arbitrary and non-invertible because
    inversion only requires recomputing s(a), t(a) from the unchanged half.
    """

    def __init__(self, in_channel, filter_size=512, affine=True):
        super().__init__()

        self.affine = affine

        self.net = nn.Sequential(
            nn.Conv2d(in_channel // 2, filter_size, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(filter_size, filter_size, 1),
            nn.ReLU(inplace=True),
            ZeroConv2d(filter_size, in_channel if self.affine else in_channel // 2),
        )

        self.net[0].weight.data.normal_(0, 0.05)
        self.net[0].bias.data.zero_()

        self.net[2].weight.data.normal_(0, 0.05)
        self.net[2].bias.data.zero_()

    def forward(self, input):
        in_a, in_b = input.chunk(2, 1)

        if self.affine:
            log_s, t = self.net(in_a).chunk(2, 1)
            # s = torch.exp(log_s)
            # The rosinality implementation uses sigmoid(log_s + 2) instead of
            # exp(log_s). This bounds scale early in training and was reported
            # to be more stable in that implementation.
            s = F.sigmoid(log_s + 2)
            # out_a = s * in_a + t
            out_b = (in_b + t) * s

            # Only the transformed half contributes to the Jacobian
            # determinant. The unchanged half gives an identity block.
            logdet = torch.sum(torch.log(s).view(input.shape[0], -1), 1)

        else:
            # Additive coupling is the NICE special case with scale fixed to 1,
            # hence log determinant 0.
            net_out = self.net(in_a)
            out_b = in_b + net_out
            logdet = None

        return torch.cat([in_a, out_b], 1), logdet

    def reverse(self, output):
        out_a, out_b = output.chunk(2, 1)

        if self.affine:
            log_s, t = self.net(out_a).chunk(2, 1)
            # s = torch.exp(log_s)
            s = F.sigmoid(log_s + 2)
            # in_a = (out_a - t) / s
            # Inverse of out_b = (in_b + t) * s.
            in_b = out_b / s - t

        else:
            net_out = self.net(out_a)
            in_b = out_b - net_out

        return torch.cat([out_a, in_b], 1)


class Flow(nn.Module):
    """One Glow flow step: ActNorm -> invertible 1x1 conv -> coupling.

    This is the canonical ordering from Glow. ActNorm rescales features,
    invertible convolution mixes channels, and the coupling layer performs the
    expressive nonlinear part while preserving tractable inversion and logdet.
    """

    def __init__(self, in_channel, affine=True, conv_lu=True):
        super().__init__()

        self.actnorm = ActNorm(in_channel)

        if conv_lu:
            self.invconv = InvConv2dLU(in_channel)

        else:
            self.invconv = InvConv2d(in_channel)

        self.coupling = AffineCoupling(in_channel, affine=affine)

    def forward(self, input):
        # Accumulate log determinants from each invertible sub-transform. This
        # is the log|det df/dx| term in the change-of-variables formula.
        out, logdet = self.actnorm(input)
        out, det1 = self.invconv(out)
        out, det2 = self.coupling(out)

        logdet = logdet + det1
        if det2 is not None:
            logdet = logdet + det2

        return out, logdet

    def reverse(self, output):
        # Reverse applies the exact inverses in the opposite order.
        input = self.coupling.reverse(output)
        input = self.invconv.reverse(input)
        input = self.actnorm.reverse(input)

        return input


def gaussian_log_p(x, mean, log_sd):
    """Elementwise diagonal-Gaussian log density for latent variables."""

    return -0.5 * log(2 * pi) - log_sd - 0.5 * (x - mean) ** 2 / torch.exp(2 * log_sd)


def gaussian_sample(eps, mean, log_sd):
    """Reparameterized sample: z = mean + std * epsilon."""

    return mean + torch.exp(log_sd) * eps


class Block(nn.Module):
    """Multi-scale Glow block.

    RealNVP and Glow use a multi-scale architecture: squeeze spatial resolution
    into channels, apply several flow steps, then optionally split off half the
    channels as latent variables. The split reduces memory/computation and lets
    shallow levels model fine details while deeper levels model coarser
    structure.
    """

    def __init__(self, in_channel, n_flow, split=True, affine=True, conv_lu=True):
        super().__init__()

        # Squeeze: (C, H, W) -> (4C, H/2, W/2). This reshaping is exactly
        # invertible and has determinant 1, so it adds no logdet term.
        squeeze_dim = in_channel * 4

        self.flows = nn.ModuleList()
        for i in range(n_flow):
            self.flows.append(Flow(squeeze_dim, affine=affine, conv_lu=conv_lu))

        self.split = split

        if split:
            # For split blocks, half the channels continue through the model and
            # half become latent z. The continuing half predicts a conditional
            # Gaussian prior for the split-off half.
            self.prior = ZeroConv2d(in_channel * 2, in_channel * 4)

        else:
            # Final block: all remaining channels become latent variables. The
            # prior is unconditional, implemented by conditioning on zeros.
            self.prior = ZeroConv2d(in_channel * 4, in_channel * 8)

    def forward(self, input):
        b_size, n_channel, height, width = input.shape
        # Squeeze operation written explicitly so the dimensions are visible:
        # neighboring 2x2 pixels are rearranged into channels.
        squeezed = input.view(b_size, n_channel, height // 2, 2, width // 2, 2)
        squeezed = squeezed.permute(0, 1, 3, 5, 2, 4)
        out = squeezed.contiguous().view(b_size, n_channel * 4, height // 2, width // 2)

        logdet = 0

        for flow in self.flows:
            out, det = flow(out)
            logdet = logdet + det

        if self.split:
            # Factor out half of the channels as latent variables at this scale.
            out, z_new = out.chunk(2, 1)
            mean, log_sd = self.prior(out).chunk(2, 1)
            log_p = gaussian_log_p(z_new, mean, log_sd)
            log_p = log_p.view(b_size, -1).sum(1)

        else:
            # Last block has no continuing output; its whole tensor is modeled
            # by an unconditional learned Gaussian prior.
            zero = torch.zeros_like(out)
            mean, log_sd = self.prior(zero).chunk(2, 1)
            log_p = gaussian_log_p(out, mean, log_sd)
            log_p = log_p.view(b_size, -1).sum(1)
            z_new = out

        return out, logdet, log_p, z_new

    def reverse(self, output, eps=None, reconstruct=False):
        input = output

        if reconstruct:
            # Reconstruction path: reuse exact latent tensors from the forward
            # pass. This should invert the model up to numerical precision.
            if self.split:
                input = torch.cat([output, eps], 1)

            else:
                input = eps

        else:
            # Sampling path: draw missing latent variables from the learned
            # Gaussian priors. The caller supplies eps ~ N(0, I), often scaled
            # by a temperature to trade diversity for sharpness.
            if self.split:
                mean, log_sd = self.prior(input).chunk(2, 1)
                z = gaussian_sample(eps, mean, log_sd)
                input = torch.cat([output, z], 1)

            else:
                zero = torch.zeros_like(input)
                # zero = F.pad(zero, [1, 1, 1, 1], value=1)
                mean, log_sd = self.prior(zero).chunk(2, 1)
                z = gaussian_sample(eps, mean, log_sd)
                input = z

        for flow in self.flows[::-1]:
            input = flow.reverse(input)

        b_size, n_channel, height, width = input.shape

        # Inverse squeeze: (4C, H, W) -> (C, 2H, 2W).
        unsqueezed = input.view(b_size, n_channel // 4, 2, 2, height, width)
        unsqueezed = unsqueezed.permute(0, 1, 4, 2, 5, 3)
        unsqueezed = unsqueezed.contiguous().view(
            b_size, n_channel // 4, height * 2, width * 2
        )

        return unsqueezed


class Glow(nn.Module):
    """Full multi-scale Glow model.

    Forward maps an image to a list of latent tensors and returns:
        log_p_sum: log probability under all learned Gaussian priors
        logdet: accumulated log-determinant of the invertible transform
        z_outs: latent tensors needed for reconstruction or sampling
    """

    def __init__(
        self, in_channel, n_flow, n_block, affine=True, conv_lu=True
    ):
        super().__init__()

        self.blocks = nn.ModuleList()
        n_channel = in_channel
        for i in range(n_block - 1):
            self.blocks.append(Block(n_channel, n_flow, affine=affine, conv_lu=conv_lu))
            # After a split block, the continuing representation has half of the
            # squeezed channels: 4C / 2 = 2C.
            n_channel *= 2
        self.blocks.append(Block(n_channel, n_flow, split=False, affine=affine))

    def forward(self, input):
        log_p_sum = 0
        logdet = 0
        out = input
        z_outs = []

        for block in self.blocks:
            out, det, log_p, z_new = block(out)
            z_outs.append(z_new)
            logdet = logdet + det

            if log_p is not None:
                log_p_sum = log_p_sum + log_p

        return log_p_sum, logdet, z_outs

    def reverse(self, z_list, reconstruct=False):
        # Start at the deepest latent and invert blocks back to image space.
        for i, block in enumerate(self.blocks[::-1]):
            if i == 0:
                input = block.reverse(z_list[-1], z_list[-1], reconstruct=reconstruct)

            else:
                input = block.reverse(input, z_list[-(i + 1)], reconstruct=reconstruct)

        return input


# %%
def calc_z_shapes(n_channel, input_size, n_flow, n_block):
    """Shapes of all latent tensors needed for sampling.

    These are determined purely by the squeeze/split pattern. `n_flow` is unused
    because changing the number of flow steps does not change tensor shapes.
    """

    z_shapes = []

    for i in range(n_block - 1):
        input_size //= 2
        n_channel *= 2

        z_shapes.append((n_channel, input_size, input_size))

    input_size //= 2
    z_shapes.append((n_channel * 4, input_size, input_size))

    return z_shapes


def calc_loss(log_p, logdet, image_size, n_bins, n_channels=3):
    """Negative log likelihood in bits per dimension.

    The `-log(n_bins) * n_pixel` term accounts for uniform dequantization of
    discrete image pixels. Reporting bits/dim is standard for flow likelihoods;
    see Theis et al. (2016) for why likelihoods should be compared carefully
    across preprocessing choices.
    """

    n_pixel = image_size * image_size * n_channels

    # Change of variables: log p(x) = log p(z) + logdet. The dequantization
    # constant converts density on continuous dequantized values back to a
    # probability mass scale for discrete pixels.
    loss = -log(n_bins) * n_pixel
    loss = loss + logdet + log_p

    return (
        (-loss / (log(2) * n_pixel)).mean(),
        (log_p / (log(2) * n_pixel)).mean(),
        (logdet / (log(2) * n_pixel)).mean(),
    )



# %%
device = torch.device("mps") # replace with CPU or CUDA depending on your system

# Hyperparameters chosen for a small MNIST teaching run, not the large CelebA-HQ
# setting used in the Glow paper.
N_BITS = 5
N_FLOW = 32
N_BLOCK = 4
N_SAMPLE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 5
SAMPLING_TEMP = 0.7
USE_LR = True
USE_AFFINE_COUPLING = True
BATCH_SIZE=16
IMAGE_SIZE=32 # 64 for original implementation
IMAGE_CHANNELS = 1

# %%
# Fixed latent noise used for visualizing sampling progress during training.
# Multiplying by a temperature below 1.0 samples closer to the Gaussian mean,
# often producing cleaner but less diverse images.
z_sample = []
z_shapes = calc_z_shapes(IMAGE_CHANNELS, IMAGE_SIZE, N_FLOW, N_BLOCK)
for z in z_shapes:
    z_new = torch.randn(N_SAMPLE, * z) * SAMPLING_TEMP
    z_sample.append(z_new.to(device))

# %%
z_sample[0].shape

# %%
z_sample[1].shape

# %%
z_sample[2].shape

# %%
z_sample[3].shape

# %%
img_transforms = transforms.Compose(
    [
        #transforms.Resize(IMAGE_SIZE), # for other datasets that is not MNIST, resizing is applicable
        # Glow expects sizes divisible by 2^N_BLOCK. MNIST is 28x28, so padding
        # by 2 makes it 32x32 for four squeeze operations.
        transforms.Pad(2), # MNIST Only
        transforms.ToTensor(),
    ]
)

dataset = datasets.MNIST(root="mnist/", transform=img_transforms, download=True)

train_dl = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

n_bins = 2.0 ** N_BITS

model = Glow(
    IMAGE_CHANNELS, N_FLOW, N_BLOCK, affine=USE_AFFINE_COUPLING, conv_lu=USE_LR
)

model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
writer_real = SummaryWriter(f"logs/glow_real_%s" % timestamp)
writer_pred = SummaryWriter(f"logs/glow_pred_%s" % timestamp)
writer_fake = SummaryWriter(f"logs/glow_fake_%s" % timestamp)

i = -1
for epoch in range(NUM_EPOCHS):

    with tqdm(desc="Epoch %d" % epoch, total=len(train_dl)) as pbar:
        for batch_idx, (image, _) in enumerate(train_dl):
            image = image.to(device)

            image = image * 255.0

            if N_BITS < 8:
                # Reduce bit depth, a common flow-model preprocessing choice.
                # Fewer bins make optimization easier at the cost of detail.
                image = torch.floor(image / (2 ** (8 - N_BITS)))

            image = image / n_bins - 0.5 # center around 0 with range: -0.5 to 0.5

            if i == -1:
                with torch.no_grad():
                    # Uniform dequantization: add U[0, 1/n_bins) noise so the
                    # continuous density model is trained on continuous inputs
                    # rather than point masses at discrete pixel values.
                    log_p, logdet, _ = model(
                        image + torch.rand_like(image) / n_bins
                    )

                    i += 1
                    pbar.update(1)
                    continue # data-dependent initialization for ActNorm; skip this batch for optimization
            else:
                log_p, logdet, _ = model(image + torch.rand_like(image) / n_bins)

            logdet = logdet.mean()

            loss, log_p, log_det = calc_loss(log_p, logdet, IMAGE_SIZE, n_bins)
            model.zero_grad()
            loss.backward()
            #warmup_lr = LEARNING_RATE * min(1, i * BATCH_SIZE / (50000 * 10)) # ramping function
            warmup_lr = LEARNING_RATE
            optimizer.param_groups[0]["lr"] = warmup_lr
            optimizer.step()

            pbar.set_postfix({"Loss": f"{loss.item():.5f}", "logP": f"{log_p.item():.5f}", "logdet": f"{log_det.item():.5f}", "lr": f"{optimizer.param_groups[0]['lr']:.7f}"})
            writer_fake.add_scalar("loss", loss.item(), global_step=i)
            writer_fake.add_scalar("logP", log_p.item(), global_step=i)
            writer_fake.add_scalar("logdet", log_det.item(), global_step=i)
            writer_fake.add_scalar("lr", optimizer.param_groups[0]["lr"], global_step=i)

            if i % 100 == 0:
                with torch.no_grad():
                    fake = model.reverse(z_sample).cpu().data # produce fake image

                    # Exact reconstruction: encode the current image to z, then
                    # reverse using the same z values instead of new samples.
                    _, _, z_outs = model(image)
                    real_pred = model.reverse(z_outs, reconstruct=True)

                    img_grid_real = torchvision.utils.make_grid(image[:32], normalize=True)
                    img_grid_pred = torchvision.utils.make_grid(real_pred[:32], normalize=True)
                    img_grid_fake = torchvision.utils.make_grid(fake[:32], normalize=True, value_range=(-0.5,0.5))

                    writer_real.add_image("Real", img_grid_real, global_step=i)
                    writer_real.add_image("Pred", img_grid_pred, global_step=i)
                    writer_fake.add_image("Fake", img_grid_fake, global_step=i)
            
            pbar.update(1)
            i += 1

# %%
torch.save(model.state_dict(), "glow-normflow.pth")

# %% [markdown]
# # Generate

# %%
model = Glow(
    IMAGE_CHANNELS, N_FLOW, N_BLOCK, affine=USE_AFFINE_COUPLING, conv_lu=USE_LR
)

model.load_state_dict(torch.load("glow-normflow.pth", map_location=torch.device('cpu')))
model.to("mps")

# %%
import math

# %%
z_sample = []
z_shapes = calc_z_shapes(IMAGE_CHANNELS, IMAGE_SIZE, N_FLOW, N_BLOCK)
for z in z_shapes:
    z_new = torch.randn(N_SAMPLE, * z) * 0.7
    z_sample.append(z_new.to(device))

# %%
fake = model.reverse(z_sample).cpu().data # produce fake image

# %%
fake.shape

# %%
from matplotlib import pylab as plt

# %%
plt.imshow(torchvision.utils.make_grid(fake, nrow=10, normalize=True).permute([1,2,0]).cpu())

