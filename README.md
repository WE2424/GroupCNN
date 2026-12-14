# Group Equivariant Neural Networks: Implementing Rotation Invariance

Author: Wim van Duuren

## Aim

Build CNNs that are invariant to rotations of the input by design, and test them on EuroSAT satellite images, where orientation has no meaning. We implement:

1. the $C_4$ group convolution (rotations by 90 degrees),
2. a general $C_n$ group convolution for any $n$ (e.g. $C_8$, rotations by 45 degrees),
3. bonus: a DCGAN built from group convolutions,
4. hardcore: $SO(2)$-steerable convolutions (continuous rotations).

## Files

| file | content |
|---|---|
| `models.py` | All code: data loading, training / evaluation / saving, standard CNN, $C_n$ lifting and group convolutions and `GroupCNN`, the GANs, the steerable CNN, and tests |
| `GroupCNN.ipynb` | Runs everything: equivariance checks, EuroSAT experiments, GANs, steerable checks |
| `REPORT.md` | Technical report: theory, implementation, results |
| `models/` | Trained models (`.pt`), `results.json`, loss plot and GAN samples (created by the notebook) |

## Methodology

- Group feature maps are tensors `(B, C, n, H, W)`, where axis 2 is the rotation.
- The lifting convolution applies every filter in its $n$ rotated versions. The group convolution also shifts the rotation axis of the filter cyclically. Both are implemented as one ordinary `conv2d` with a larger filter bank.
- A max over rotations followed by a max + mean over space makes the output invariant to rotations.
- For $n = 1, 2, 4$ the filters are rotated exactly (`rot90`); for other $n$ with bilinear interpolation, so equivariance is only approximate.
- Models are trained on unrotated EuroSAT images (80/20 split) and tested on the test set rotated by 0, 90, 180, 270 and 45 degrees.

## How to run

Requirements: Python 3.11, `torch`, `torchvision`, `tqdm`, `matplotlib`, `jupyter`. Put EuroSAT RGB in `data/eurosat/EuroSAT_RGB/` (one folder per class, https://github.com/phelber/EuroSAT).

- `python3.11 models.py` runs the equivariance tests (no training).
- In `GroupCNN.ipynb`, set `QUICK = True` to check that the pipeline works (small subset, 1 epoch, saved to `models/quick/`), or `QUICK = False` for the full runs (saved to `models/`).
- Trained models are loaded from `models/` if they exist, so they are trained only once. Delete a `.pt` file to retrain that model.
- The code uses CUDA, then Apple MPS, then CPU, whichever is available.

## Key results

The equivariance checks pass: the $C_4$ and $C_8$ models are invariant to 90 degree rotations up to floating point error ($\sim 10^{-7}$), while a standard CNN is not. The steerable kernels satisfy the $SO(2)$ constraint for arbitrary angles (error $\sim 10^{-15}$).

EuroSAT test accuracy (10 epochs, no augmentation, test set rotated by the given angle):

| model | params | 0 deg | 90 deg | 180 deg | 270 deg | 45 deg |
|---|---|---|---|---|---|---|
| standard CNN | 729,322 | 0.819 | 0.789 | 0.801 | 0.794 | 0.611 |
| $C_1$ (same layout, no rotations) | 111,786 | 0.828 | 0.822 | 0.826 | 0.821 | 0.573 |
| $C_4$ | 107,274 | 0.846 | 0.846 | 0.846 | 0.846 | 0.611 |
| $C_8$ | 109,405 | 0.850 | 0.850 | 0.850 | 0.850 | 0.512 |
| steerable | 26,830 | 0.854 | 0.854 | 0.854 | 0.854 | 0.623 |

- The equivariant models have exactly the same accuracy under 90 degree rotations, and are also 2.7 to 3.5 points better than the standard CNN on upright images, with 7 to 27 times fewer parameters.
- At 45 degrees every model drops (the image corners are lost), and $C_8$ surprisingly most.
- The group DCGAN gives smoother samples without checkerboard artifacts, but its discriminator dominates and it trains 19 times slower.

The full analysis is in `REPORT.md`. The whole notebook takes about 4.5 hours the first time on an Intel MacBook (MPS); after that the models are loaded from `models/`.
