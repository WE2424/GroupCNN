"""All models and helpers for the Group CNN project. Import from the notebook:

    from models import *

Contents
    Part 0: device, EuroSAT data, training / evaluation / saving
    Part 1: standard CNN (baseline)
    Part 2: C_n group convolutions (C4 is n=4, the general case any n)
    Part 3: DCGAN with group convolutions (bonus)
    Part 4: SO(2)-steerable convolutions (hardcore)
    Part 5: tests (forward passes only, nothing is trained)

    python3.11 models.py    # runs the tests
"""

import functools
import json
import math
import os
import time
from statistics import mean

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm


# =====================================================================================
# Part 0: device, data, training
# =====================================================================================

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def eurosat_loaders(n_train=21600, n_test=5400, batch_size=128, image_size=64, seed=0,
                    root="data/eurosat/EuroSAT_RGB"):
    """Random train/test split of EuroSAT RGB (27,000 images, 10 classes, 64x64).
    The default sizes are the full 80/20 split."""
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms

    tfm = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    ds = datasets.ImageFolder(root, transform=tfm)
    generator = torch.Generator().manual_seed(seed)
    train_ds, test_ds, _ = random_split(ds, [n_train, n_test, len(ds) - n_train - n_test], generator=generator)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256)
    return train_loader, test_loader


def train(net, optimizer, loader, epochs=2, device=None):
    """Returns the mean training loss of every epoch."""
    device = device or get_device()
    net.to(device).train()
    criterion = nn.CrossEntropyLoss()
    losses = []

    for _ in tqdm(range(epochs), desc="Epoch", leave=False):
        running_loss = []
        t = tqdm(loader, desc="batch", leave=False)
        for x, y in t:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(net(x), y)
            running_loss.append(loss.item())
            loss.backward()
            optimizer.step()
            t.set_description(f"Training loss: {mean(running_loss):.4f}")
        losses.append(mean(running_loss))
        print(f"Epoch loss: {losses[-1]:.4f}")
    return losses


def rotate_image(x, deg):
    """Rotate a batch of images by deg degrees. Multiples of 90 are exact (rot90), other angles
    are bilinearly interpolated and the corners that fall outside are set to zero."""
    if deg % 90 == 0:
        return torch.rot90(x, int(deg // 90) % 4, (-2, -1))
    t = math.radians(deg)
    A = x.new_tensor([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0]])
    grid = F.affine_grid(A.expand(x.size(0), 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def evaluate(net, loader, rotation=0, device=None):
    """Returns accuracy on the loader, with every test image rotated by `rotation` degrees."""
    device = device or get_device()
    net.to(device).eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if rotation:
            x = rotate_image(x, rotation)
        correct += (net(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def train_or_load(net, name, loader, epochs, lr=1e-3, folder="models", device=None):
    """Load folder/name.pt if it exists, otherwise train and save it there.
    Returns the history dict (epoch losses and training time)."""
    path = f"{folder}/{name}.pt"
    if os.path.exists(path):
        ckpt = torch.load(path, map_location="cpu")
        net.load_state_dict(ckpt["state_dict"])
        print(f"loaded {path}")
        return ckpt["history"]
    start = time.time()
    losses = train(net, torch.optim.Adam(net.parameters(), lr=lr), loader, epochs=epochs, device=device)
    history = {"losses": losses, "seconds": time.time() - start, "epochs": epochs}
    os.makedirs(folder, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "history": history}, path)
    print(f"saved {path}")
    return history


def save_results(results, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


# =====================================================================================
# Part 1: standard CNN (baseline)
# =====================================================================================

class CNN(nn.Module):
    """Two conv blocks + MLP head.

    in_channels: 1 for grayscale (MNIST), 3 for RGB (EuroSAT)
    num_classes: 10 for both MNIST and EuroSAT
    image_size:  28 for MNIST, 64 for EuroSAT
    """

    def __init__(self, in_channels=3, num_classes=10, image_size=64):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 32, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.flatten = nn.Flatten()

        # Work out the flattened size from the image size, so any input shape works.
        with torch.no_grad():
            n_flat = self.flatten(
                self.features(torch.zeros(1, in_channels, image_size, image_size))
            ).shape[1]

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(n_flat, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.flatten(self.features(x)))


# =====================================================================================
# Part 2: C_n group convolutions
# =====================================================================================
#
# n = 1, 2, 4 divide 90 degrees, so filters are rotated exactly with rot90.
# Any other n (3, 6, 8, 12, ...) needs interpolated filter rotations, so
# equivariance is only approximate. A circular mask is applied to the filters
# in that case so that rotated filters do not have different corner supports.

@functools.lru_cache(maxsize=None)
def rotation_matrix(k, r, n):
    """(k*k, k*k) matrix M such that w.flatten() @ M is the k x k filter w rotated by r * 360/n degrees
    with bilinear interpolation. Row i is the rotated i-th unit filter (rotation is linear in w)."""
    theta = 2 * math.pi * r / n    # affine_grid maps output -> input coordinates
    c, s = math.cos(theta), math.sin(theta)
    A = torch.tensor([[c, -s, 0.0], [s, c, 0.0]])
    eye = torch.eye(k * k).reshape(k * k, 1, k, k)
    grid = F.affine_grid(A.expand(k * k, 2, 3), eye.shape, align_corners=False)
    out = F.grid_sample(eye, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(k * k, k * k)


def rotate_filters(w, r, n):
    """Rotate the last two dims of w by r * 360/n degrees (same direction as rot90)."""
    if 4 % n == 0:
        return torch.rot90(w, r * (4 // n), (-2, -1))
    k = w.shape[-1]
    M = rotation_matrix(k, r, n).to(w.device, w.dtype)
    return (w.reshape(-1, k * k) @ M).reshape(w.shape)


def circular_mask(k):
    coords = torch.arange(k) - (k - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return ((xx ** 2 + yy ** 2) <= (k / 2) ** 2).float()


class LiftingConvolution(nn.Module):
    """Lifting convolution Z^2 -> C_n. (B, C_in, H, W) -> (B, C_out, n, H', W'); axis 2 is the rotation.
    One filter bank is applied in all n rotated versions."""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, n=4):
        super().__init__()
        self.n = n
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.register_buffer("mask", circular_mask(kernel_size) if 4 % n else torch.ones(kernel_size, kernel_size))

        nn.init.kaiming_uniform_(self.weight.data, a=np.sqrt(5))

    def forward(self, x):
        weights_list = []
        for r in range(self.n):
            weights = rotate_filters(self.weight, r, self.n)
            weights_list.append(weights)
        weights = torch.stack(weights_list, dim=1) * self.mask   # (C_out, n, C_in, k, k)
        weights = weights.reshape(self.out_channels * self.n, self.in_channels, self.kernel_size, self.kernel_size)
        batch, _, _, _ = x.shape
        y = F.conv2d(x, weights, stride=self.stride, padding=self.padding)
        y = y.view(batch, self.out_channels, self.n, *y.shape[-2:])
        return y + self.bias.view(1, -1, 1, 1, 1)


class GroupConvolution(nn.Module):
    """Group convolution C_n -> C_n. (B, C_in, n, H, W) -> (B, C_out, n, H', W').
    For output rotation r the filter is rotated spatially by r * 360/n degrees AND its
    rotation axis is cyclically shifted by r, which is what makes the layer equivariant."""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, n=4):
        super().__init__()
        self.n = n
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, n, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.register_buffer("mask", circular_mask(kernel_size) if 4 % n else torch.ones(kernel_size, kernel_size))

        nn.init.kaiming_uniform_(self.weight.data, a=np.sqrt(5))

    def forward(self, x):
        weights_list = []
        for r in range(self.n):
            weights = rotate_filters(self.weight, r, self.n)
            weights = torch.roll(weights, shifts=r, dims=2)
            weights_list.append(weights)
        weights = torch.stack(weights_list, dim=1) * self.mask   # (C_out, n, C_in, n, k, k)
        weights = weights.reshape(self.out_channels * self.n, self.in_channels * self.n, self.kernel_size, self.kernel_size)
        batch, channels, group_size, height, width = x.shape
        x = x.reshape(batch, channels * group_size, height, width)
        y = F.conv2d(x, weights, stride=self.stride, padding=self.padding)
        y = y.view(batch, self.out_channels, self.n, *y.shape[-2:])
        return y + self.bias.view(1, -1, 1, 1, 1)


class MaxPoolWrapper(nn.Module):
    """Spatial max-pool on (B, C, n, H, W), applied to each rotation separately."""

    def __init__(self, kernel_size=2, stride=2):
        super().__init__()
        self.kernel_size = kernel_size
        self.pool = nn.MaxPool2d(kernel_size, stride)

    def forward(self, x):
        batch, channels, group_size, height, width = x.shape
        x = x.reshape(batch, channels * group_size, height, width)
        y = self.pool(x)
        return y.view(batch, channels, group_size, *y.shape[-2:])


class GroupCNN(nn.Module):
    """C_n group CNN: lifting conv -> pool -> group conv -> pool -> max over rotations
    -> max + mean over space -> MLP. The output is invariant to C_n rotations
    (exact for n = 1, 2, 4; for other n exact only for rotations by multiples of 90 degrees).
    n=1 gives an ordinary CNN with exactly the same layout (no rotation sharing)."""

    def __init__(self, in_channels=3, n=4, channels=32, num_classes=10):
        super().__init__()

        kernel_size = 5
        padding = 2
        stride = 1

        self.features = nn.Sequential(
            LiftingConvolution(in_channels, channels, kernel_size, padding, stride, n),
            nn.ReLU(),
            MaxPoolWrapper(2, 2),
            GroupConvolution(channels, channels, kernel_size, padding, stride, n),
            nn.ReLU(),
            MaxPoolWrapper(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(2 * channels, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.max(dim=2)[0]                                            # max over rotations
        x = torch.cat([x.amax(dim=(2, 3)), x.mean(dim=(2, 3))], dim=1)   # max + mean over space
        y = self.classifier(x)
        return y


# =====================================================================================
# Part 3: DCGAN with group convolutions (the "bonus")
# =====================================================================================

class Upsample2x(nn.Module):
    """Nearest-neighbour 2x upsampling of the spatial axes (the last two), works on any device."""

    def forward(self, x):
        return x.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


class StandardGenerator(nn.Module):
    """Standard DCGAN generator: z (B, nz, 1, 1) -> image (B, C, 32, 32)."""

    def __init__(self, nz=64, c=64, img_channels=3):
        super().__init__()
        self.nz = nz
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz, 4 * c, 4, 1, 0, bias=False), nn.BatchNorm2d(4 * c), nn.ReLU(True),      # 4x4
            nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1, bias=False), nn.BatchNorm2d(2 * c), nn.ReLU(True),   # 8x8
            nn.ConvTranspose2d(2 * c, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),           # 16x16
            nn.ConvTranspose2d(c, img_channels, 4, 2, 1), nn.Tanh(),                                       # 32x32
        )

    def sample_latent(self, batch):
        return torch.randn(batch, self.nz, 1, 1)

    def forward(self, z):
        return self.net(z)


class StandardDiscriminator(nn.Module):
    """Standard DCGAN discriminator: image (B, C, 32, 32) -> logit (B,)."""

    def __init__(self, c=64, img_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, c, 4, 2, 1), nn.LeakyReLU(0.2, True),                                   # 16
            nn.Conv2d(c, 2 * c, 4, 2, 1, bias=False), nn.BatchNorm2d(2 * c), nn.LeakyReLU(0.2, True),      # 8
            nn.Conv2d(2 * c, 4 * c, 4, 2, 1, bias=False), nn.BatchNorm2d(4 * c), nn.LeakyReLU(0.2, True),  # 4
            nn.Conv2d(4 * c, 1, 4, 1, 0),                                                                   # 1
        )

    def forward(self, x):
        return self.net(x).view(-1)


class GroupGenerator(nn.Module):
    """Generator built from C_n group convolutions.

    The latent is itself a group feature map (B, nz, n, 4, 4) of i.i.d. noise. Its distribution
    is invariant under rotations, and every layer is equivariant (nearest-neighbour upsampling,
    group convs, BatchNorm3d shared over the group axis, elementwise ReLU), so G(rot z) = rot G(z).
    The group axis is averaged away at the end, giving an ordinary image.
    The generated distribution is therefore invariant to C_n rotations (exact for 90-degree rotations).
    """

    def __init__(self, nz=16, c=40, img_channels=3, n=4):
        super().__init__()
        self.nz, self.n = nz, n

        def up(ci, co):
            return nn.Sequential(
                Upsample2x(),
                GroupConvolution(ci, co, 3, padding=1, n=n), nn.BatchNorm3d(co), nn.ReLU(True),
            )

        self.net = nn.Sequential(
            GroupConvolution(nz, 4 * c, 3, padding=1, n=n), nn.BatchNorm3d(4 * c), nn.ReLU(True),   # 4x4
            up(4 * c, 2 * c),                                                                # 8x8
            up(2 * c, c),                                                                    # 16x16
            Upsample2x(),
            GroupConvolution(c, img_channels, 3, padding=1, n=n),                                   # 32x32
        )

    def sample_latent(self, batch):
        return torch.randn(batch, self.nz, self.n, 4, 4)

    def forward(self, z):
        return torch.tanh(self.net(z).mean(dim=2))   # average over the group axis


class GroupDiscriminator(nn.Module):
    """Discriminator from C_n group convs. Max over the group axis + global spatial mean make
    the logit invariant to C_n rotations of the input image. Use it for data without a canonical
    orientation (e.g. satellite images), not for digits (6 vs 9)."""

    def __init__(self, c=40, img_channels=3, n=4):
        super().__init__()
        self.net = nn.Sequential(
            LiftingConvolution(img_channels, c, 3, padding=1, n=n), nn.LeakyReLU(0.2), MaxPoolWrapper(2, 2),                  # 16
            GroupConvolution(c, 2 * c, 3, padding=1, n=n), nn.BatchNorm3d(2 * c), nn.LeakyReLU(0.2), MaxPoolWrapper(2, 2),   # 8
            GroupConvolution(2 * c, 4 * c, 3, padding=1, n=n), nn.BatchNorm3d(4 * c), nn.LeakyReLU(0.2), MaxPoolWrapper(2, 2),  # 4
        )
        self.fc = nn.Linear(4 * c, 1)

    def forward(self, x):
        f = self.net(x).max(dim=2)[0]
        return self.fc(f.mean(dim=(2, 3))).view(-1)


def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)


def train_gan(kind="group", epochs=5, batch_size=64, n=4, folder="models", max_batches=None, device=None):
    """Train a GAN on EuroSAT (32x32 RGB), or load it from folder/gan_{kind}.pt if it exists.
    kind: 'standard' or 'group'. Samples of every epoch go to folder/gan_samples/{kind}/."""
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms, utils

    device = device or get_device()
    if kind == "group":
        G, D = GroupGenerator(n=n), GroupDiscriminator(n=n)
    else:
        G, D = StandardGenerator(), StandardDiscriminator()
        G.apply(weights_init), D.apply(weights_init)
    print(f"{kind}: G {n_params(G):,} params, D {n_params(D):,} params")
    G, D = G.to(device), D.to(device)

    path = f"{folder}/gan_{kind}.pt"
    if os.path.exists(path):
        ckpt = torch.load(path, map_location="cpu")
        G.load_state_dict(ckpt["G"]), D.load_state_dict(ckpt["D"])
        print(f"loaded {path}")
        return G, D, ckpt["history"]

    tfm = transforms.Compose([transforms.Resize(32), transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    loader = DataLoader(datasets.ImageFolder("data/eurosat/EuroSAT_RGB", transform=tfm), batch_size=batch_size, shuffle=True)

    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    torch.manual_seed(0)
    fixed_z = G.sample_latent(64).to(device)
    os.makedirs(f"{folder}/gan_samples/{kind}", exist_ok=True)
    history = {"loss_D": [], "loss_G": []}
    start = time.time()

    for epoch in range(epochs):
        for i, (real, _) in enumerate(tqdm(loader, desc=f"epoch {epoch + 1}", leave=False)):
            if max_batches and i >= max_batches:
                break
            real = real.to(device)
            b = real.size(0)
            ones, zeros = torch.ones(b, device=device), torch.zeros(b, device=device)
            fake = G(G.sample_latent(b).to(device))
            loss_d = bce(D(real), ones) + bce(D(fake.detach()), zeros)
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()
            loss_g = bce(D(fake), ones)
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
        history["loss_D"].append(loss_d.item()); history["loss_G"].append(loss_g.item())
        print(f"epoch {epoch + 1}: loss_D {loss_d.item():.3f}  loss_G {loss_g.item():.3f}")
        with torch.no_grad():
            G.eval(); utils.save_image(G(fixed_z) * 0.5 + 0.5, f"{folder}/gan_samples/{kind}/epoch_{epoch + 1}.png", nrow=8); G.train()
    history["seconds"] = time.time() - start
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "history": history}, path)
    print(f"saved {path}")
    return G, D, history


# =====================================================================================
# Part 4: SO(2)-steerable convolutions (the "hardcore")
# =====================================================================================
#
# Feature fields are labelled by an angular frequency m (an irrep of SO(2)):
#   m = 0  : scalar (1 channel), invariant under rotation
#   m >= 1 : 2-vector (a, b) = a + ib, rotated by the angle m * theta when the input is rotated by theta
# A kernel mapping a field of frequency m_in to one of frequency m_out is equivariant iff
#       K(R_t y) = rho_out(t) K(y) rho_in(t)^-1   for ALL angles t.
# The solutions are circular harmonics  rho(r) * exp(i s phi)  (s = m_out -/+ m_in) with free radial
# profiles; we use Gaussian rings as radial basis functions. The weights are the radial coefficients.

# Sign relating torch.rot90 on the pixel grid to the field rotation direction (checked in test_steerable).
ROT_SIGN = -1


def field_dim(m):
    return 1 if m == 0 else 2


def type_channels(field_type):
    return sum(mult * field_dim(m) for m, mult in field_type)


def harmonic_basis(m_in, m_out, X, Y, radii, sigma=0.6):
    """Basis of equivariant kernels, shape (nb, d_out, d_in, *X.shape). X, Y are arbitrary coordinates."""
    r = torch.sqrt(X ** 2 + Y ** 2)
    phi = torch.atan2(Y, X)
    centre = r < 1e-9
    basis = []

    def harmonic(s, imaginary):
        ang = s * phi
        re, im = torch.cos(ang), torch.sin(ang)
        if imaginary:                       # multiply by i
            re, im = -im, re
        if s != 0:                          # angular harmonics are undefined at the origin
            re = torch.where(centre, torch.zeros_like(re), re)
            im = torch.where(centre, torch.zeros_like(im), im)
        return re, im

    def add(s, kind):
        for rj in radii:
            if s != 0 and rj == 0:
                continue
            prof = torch.exp(-((r - rj) ** 2) / (2 * sigma ** 2))
            for imaginary in ((False,) if kind == "scalar" else (False, True)):
                re, im = harmonic(s, imaginary)
                re, im = re * prof, im * prof
                if kind == "scalar":
                    mat = [[re]]
                elif kind == "col":         # real scalar in -> vector out
                    mat = [[re], [im]]
                elif kind == "row":         # vector in -> real scalar out
                    mat = [[re, -im]]
                elif kind == "mult":        # complex multiplication by (re + i im)
                    mat = [[re, -im], [im, re]]
                else:                       # "conj": z -> (re + i im) * conj(z)
                    mat = [[re, im], [im, -re]]
                basis.append(torch.stack([torch.stack(row, 0) for row in mat], 0))

    if m_in == 0 and m_out == 0:
        add(0, "scalar")
    elif m_in == 0:
        add(m_out, "col")
    elif m_out == 0:
        add(-m_in, "row")
    else:
        add(m_out - m_in, "mult")
        add(m_out + m_in, "conj")
    return torch.stack(basis, 0)


class SteerableConv2d(nn.Module):
    """Convolution between SO(2) field types, e.g. in_type=[(0, 3)], out_type=[(0, 8), (1, 4), (2, 2)]
    (list of (frequency m, multiplicity), frequencies in increasing order). Odd kernel_size."""

    def __init__(self, in_type, out_type, kernel_size=5, padding=None):
        super().__init__()
        assert kernel_size % 2 == 1
        self.in_type, self.out_type, self.k = in_type, out_type, kernel_size
        self.padding = kernel_size // 2 if padding is None else padding
        c = (kernel_size - 1) / 2
        coords = torch.arange(kernel_size, dtype=torch.float32) - c
        Y, X = torch.meshgrid(coords, coords, indexing="ij")
        mask = ((X ** 2 + Y ** 2) <= (kernel_size / 2) ** 2).float()
        radii = [float(i) for i in range(int(c) + 1)]
        fan_in = type_channels(in_type) * len(radii)

        self.weights = nn.ParameterDict()
        for mo, no in out_type:
            for mi, ni in in_type:
                basis = harmonic_basis(mi, mo, X, Y, radii) * mask
                self.register_buffer(f"basis_{mo}_{mi}", basis)
                self.weights[f"{mo}_{mi}"] = nn.Parameter(torch.randn(no, ni, basis.shape[0]) / math.sqrt(fan_in))
        self.n_scalar = dict(out_type).get(0, 0)
        self.bias = nn.Parameter(torch.zeros(self.n_scalar)) if self.n_scalar else None   # bias only on scalars

    def kernel(self):
        rows = []
        for mo, no in self.out_type:
            cols = []
            for mi, ni in self.in_type:
                basis = getattr(self, f"basis_{mo}_{mi}")                    # (nb, d_out, d_in, k, k)
                w = self.weights[f"{mo}_{mi}"]                                # (no, ni, nb)
                K = torch.einsum("oib,bdeyx->odieyx", w, basis)               # (no, d_out, ni, d_in, k, k)
                cols.append(K.reshape(no * basis.shape[1], ni * basis.shape[2], self.k, self.k))
            rows.append(torch.cat(cols, dim=1))
        return torch.cat(rows, dim=0)

    def forward(self, x):
        y = F.conv2d(x, self.kernel(), padding=self.padding)
        if self.bias is not None:
            y = y + torch.cat([self.bias, self.bias.new_zeros(y.size(1) - self.n_scalar)]).view(1, -1, 1, 1)
        return y


class NormGate(nn.Module):
    """Equivariant nonlinearity: ReLU on scalars, z -> z * sigmoid(|z| + b) on vector fields
    (the norm |z| is rotation invariant, so rotating z commutes with this map)."""

    def __init__(self, field_type):
        super().__init__()
        self.type = field_type
        self.bias = nn.ParameterList([nn.Parameter(torch.zeros(mult)) for m, mult in field_type if m > 0])

    def forward(self, x):
        outs, i, j = [], 0, 0
        for m, mult in self.type:
            c = mult * field_dim(m)
            chunk = x[:, i:i + c]
            i += c
            if m == 0:
                outs.append(F.relu(chunk))
            else:
                v = chunk.reshape(x.size(0), mult, 2, *x.shape[2:])
                norm = torch.sqrt((v ** 2).sum(2, keepdim=True) + 1e-8)
                outs.append((v * torch.sigmoid(norm + self.bias[j].view(1, -1, 1, 1, 1))).reshape(chunk.shape))
                j += 1
        return torch.cat(outs, dim=1)


def rotate_fields(f, field_type, angle, sign=None):
    """Rotate the channels of a feature map by `angle` (field part only, not the spatial part)."""
    sign = ROT_SIGN if sign is None else sign
    outs, i = [], 0
    for m, mult in field_type:
        c = mult * field_dim(m)
        chunk = f[:, i:i + c]
        i += c
        if m == 0:
            outs.append(chunk)
        else:
            v = chunk.reshape(f.size(0), mult, 2, *f.shape[2:])
            t = sign * m * angle
            a, b = v[:, :, 0], v[:, :, 1]
            outs.append(torch.stack([math.cos(t) * a - math.sin(t) * b, math.sin(t) * a + math.cos(t) * b], 2).reshape(chunk.shape))
    return torch.cat(outs, dim=1)


class SteerableCNN(nn.Module):
    """Two steerable conv blocks (conv -> NormGate -> 2x2 average pool), then rotation-invariant readout:
    scalar fields and the norms of vector fields, pooled over space (mean and max)."""

    def __init__(self, in_channels=1, num_classes=10, kernel_size=5,
                 hidden=(((0, 8), (1, 4), (2, 2)), ((0, 12), (1, 6), (2, 3), (3, 2)))):
        super().__init__()
        t0, (t1, t2) = [(0, in_channels)], hidden
        self.out_type = list(t2)
        self.features = nn.Sequential(
            SteerableConv2d(t0, list(t1), kernel_size), NormGate(list(t1)), nn.AvgPool2d(2),
            SteerableConv2d(list(t1), list(t2), kernel_size), NormGate(list(t2)), nn.AvgPool2d(2),
        )
        self.n_inv = sum(mult for _, mult in t2)
        self.classifier = nn.Linear(2 * self.n_inv, num_classes)

    def invariants(self, f):
        """Per-pixel rotation-invariant quantities: (B, n_inv, H, W)."""
        outs, i = [], 0
        for m, mult in self.out_type:
            c = mult * field_dim(m)
            chunk = f[:, i:i + c]
            i += c
            if m == 0:
                outs.append(chunk)
            else:
                v = chunk.reshape(f.size(0), mult, 2, *f.shape[2:])
                outs.append(torch.sqrt((v ** 2).sum(2) + 1e-8))
        return torch.cat(outs, dim=1)

    def invariant_features(self, x):
        inv = self.invariants(self.features(x))
        return torch.cat([inv.mean(dim=(2, 3)), inv.amax(dim=(2, 3))], dim=1)

    def forward(self, x):
        return self.classifier(self.invariant_features(x))


class PlainCNN(nn.Module):
    """Ordinary CNN with the same readout and matching widths, as a non-equivariant baseline."""

    def __init__(self, in_channels=1, c1=20, c2=23, kernel_size=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size, padding=kernel_size // 2), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(c1, c2, kernel_size, padding=kernel_size // 2), nn.ReLU(), nn.AvgPool2d(2),
        )

    def invariant_features(self, x):
        f = self.features(x)
        return torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)


# =====================================================================================
# Part 5: tests (forward passes only, nothing is trained)
# =====================================================================================

def rot(deg):
    t = math.radians(deg)
    return torch.tensor([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]], dtype=torch.float64)


def smooth_disc_images(batch, size=32, seed=0, sigma=2.0):
    """Smooth random images that fade to zero before the border, so rotating loses no content."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 1, size, size, generator=g)
    r = torch.arange(-4, 5, dtype=torch.float32)
    ker = torch.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * sigma ** 2))
    x = F.conv2d(x, (ker / ker.sum()).view(1, 1, 9, 9), padding=4)
    yy, xx = torch.meshgrid(torch.arange(size) - (size - 1) / 2, torch.arange(size) - (size - 1) / 2, indexing="ij")
    mask = ((size / 2 - 3 - torch.sqrt(xx ** 2 + yy ** 2)) / 3).clamp(0, 1)
    return x / x.std() * mask


def test_gan():
    print("== Part 3: GAN with C_n group convolutions ==")
    torch.manual_seed(0)
    n = 4
    G, D = GroupGenerator(n=n), GroupDiscriminator(n=n)
    Gs, Ds = StandardGenerator(), StandardDiscriminator()
    print(f"parameters  group:    G {n_params(G):>9,}  D {n_params(D):>9,}")
    print(f"            standard: G {n_params(Gs):>9,}  D {n_params(Ds):>9,}")

    z = G.sample_latent(4)
    print("shapes: group G ->", tuple(G(z).shape), "| standard G ->", tuple(Gs(Gs.sample_latent(4)).shape),
          "| group D ->", tuple(D(G(z)).shape), "| standard D ->", tuple(Ds(Gs(Gs.sample_latent(4))).shape))

    act = lambda t: torch.roll(torch.rot90(t, 1, (3, 4)), 1, 2)          # rotate z: spatial rot90 + shift the group axis
    for mode in ("train", "eval"):
        G.train(mode == "train")
        err = (G(act(z)) - torch.rot90(G(z), 1, (2, 3))).abs().max().item()
        print(f"G equivariance, G(rot z) vs rot G(z) [{mode}-mode BatchNorm]: max err {err:.1e}")
    x = torch.randn(4, 3, 32, 32)
    D.eval()
    err = max((D(torch.rot90(x, k, (2, 3))) - D(x)).abs().max().item() for k in (1, 2, 3))
    print(f"D invariance, D(rot x) vs D(x) for 90/180/270 degrees: max err {err:.1e}")
    Dn = GroupDiscriminator(n=8).eval()
    err = (Dn(torch.rot90(x, 1, (2, 3))) - Dn(x)).abs().max().item()
    print(f"D invariance with n=8 (90 degrees is 2 steps): max err {err:.1e}")

    # gradient flow check only: backward pass, no optimiser step
    G.train()
    D.train()
    loss = D(G(G.sample_latent(4))).mean()
    loss.backward()
    ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in list(G.parameters()) + list(D.parameters()))
    print("gradients reach every G and D parameter and are finite (one backward pass, no update):", ok)


def test_steerable():
    print("\n== Part 4: SO(2)-steerable convolutions ==")
    torch.manual_seed(0)

    # 1. kernel constraint holds for arbitrary (continuous) angles
    worst = 0.0
    pts = torch.randn(2, 50, dtype=torch.float64) * 2
    radii = [0.0, 1.0, 2.0]
    for mi in range(4):
        for mo in range(4):
            for deg in (17.0, 45.0, 123.4, 300.0):
                Rm = rot(deg)
                X, Y = pts
                X2, Y2 = Rm @ pts
                K = harmonic_basis(mi, mo, X, Y, radii).double()
                K2 = harmonic_basis(mi, mo, X2, Y2, radii).double()
                t = math.radians(deg)
                rho = lambda m: torch.tensor([[1.0]], dtype=torch.float64) if m == 0 else \
                    torch.tensor([[math.cos(m * t), -math.sin(m * t)], [math.sin(m * t), math.cos(m * t)]], dtype=torch.float64)
                rhs = torch.einsum("de,beip,ij->bdjp", rho(mo), K, rho(mi).inverse())
                worst = max(worst, (K2 - rhs).abs().max().item())
    print(f"1. kernel constraint K(R y) = rho_out(t) K(y) rho_in(t)^-1, all m_in, m_out in 0..3, 4 angles: max err {worst:.1e}")

    # 2. exact equivariance on the pixel grid for multiples of 90 degrees
    model = SteerableCNN(in_channels=1).eval()
    x = smooth_disc_images(4)
    errs = {}
    for sign in (1, -1):
        f_rot = model.features(torch.rot90(x, 1, (2, 3)))
        expected = rotate_fields(torch.rot90(model.features(x), 1, (2, 3)), model.out_type, math.pi / 2, sign)
        errs[sign] = (f_rot - expected).abs().max().item()
    print(f"2. feature maps, 90-degree rotation of the input = rotate the fields by m*90 degrees and the grid: "
          f"max err {errs[ROT_SIGN]:.1e} (wrong sign gives {errs[-ROT_SIGN]:.1e})")
    inv_err = max((model.invariant_features(torch.rot90(x, k, (2, 3))) - model.invariant_features(x)).abs().max().item() for k in (1, 2, 3))
    print(f"   invariant readout under 90/180/270 degrees: max err {inv_err:.1e}")

    # 3. approximately equivariant for ANY angle, unlike an ordinary CNN
    print("3. relative change of the invariant features when the input is rotated by an arbitrary angle")
    print("   (change / typical difference between two different images; lower = more invariant; avg of 5 random inits)")
    x = smooth_disc_images(16, size=32, seed=1)
    other = torch.roll(x, 1, 0)
    angles = (15, 30, 45, 60, 90, 137)
    rows = {"steerable": [], "plain CNN": []}
    for name, make in (("steerable", lambda: SteerableCNN(1)), ("plain CNN", lambda: PlainCNN(1))):
        for a in angles:
            vals = []
            for s in range(5):
                torch.manual_seed(100 + s)
                m = make().eval()
                with torch.no_grad():
                    base = m.invariant_features(x)
                    vals.append(((m.invariant_features(rotate_image(x, a)) - base).norm() / (m.invariant_features(other) - base).norm()).item())
            rows[name].append(sum(vals) / len(vals))
    print("   angle      " + "".join(f"{a:>8}" for a in angles))
    for name, vals in rows.items():
        print(f"   {name:<11}" + "".join(f"{v:>8.3f}" for v in vals))
    print(f"   parameters: steerable {n_params(SteerableCNN(1)):,}, plain CNN (+ no classifier) {n_params(PlainCNN(1)):,}")


def run_tests():
    test_gan()
    test_steerable()


if __name__ == "__main__":
    run_tests()
