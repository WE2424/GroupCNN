# Group Equivariant Neural Networks: Implementing Rotation Invariance

Author: Wim van Duuren

## Overview

This project explores the mathematical principles and practical implementation of Group Equivariant Neural Networks (G-CNNs), with a focus on achieving rotation invariance. This property is essential for tasks involving data where orientation is arbitrary or unpredictable, such as remote sensing (e.g., satellite imagery like EuroSAT) or microscopy data. The project involves implementing and testing specific group convolutions like $C_4$ (Cyclic Group) and general group convolutions.

All code is in `models.py`, and every number in this report is produced by `GroupCNN.ipynb`.

## Group theory

A group $(G, *)$ is a set $G$ with an operation $* : G \times G \to G$ if it follows these four axioms:

- Closure: $\forall a, b \in G, a * b \in G.$
- Associativity: $\forall a, b, c \in G, (a * b) * c = a * (b * c).$
- Identity: $\exists e \in G \text{ s.t. } a * e = e * a = a \ \forall a \in G.$
- Inverses: $\forall a \in G, \exists a^{-1} \in G \text{ s.t. } a^{-1} * a = a * a^{-1} = e.$

Examples:
- $\mathbb{Z}^2$: integer translations $(t_1, t_2)$ with the addition operator.
- $C_4$: rotations with 0, 90, 180, and 270 degrees.
- $p4$: rotating in $C_4$ and translating in $\mathbb{Z}^2$.
  
A group acts on a set $X$ with a map $G \times X \rightarrow X, (g, x) \mapsto gx$.

Examples:
- $\mathbb{Z}^2$: $(t, x) \mapsto x + t$
- $C_4$: $(r, x) \mapsto rx$
- $p4$: $((t,r), x) \mapsto rx + t$

Definition left-regular representation:
$$
[L_g f](x) = f(g^{-1}x)
$$

## Equivariance and invariance
We have a group $G$ that acts on an input space through $L_g$ and on an output space through $L'_g$. A map $\phi$ is
- equivariant if $\phi(L_g f) = L'_g \phi(f) \ \forall g, f$
- invariant if $\phi(L_g f) = \phi(f) \ \forall g, f$

Definition cross-correlation by convolution layers:
Signal $f : \mathbb{Z}^2 \to \mathbb{R}^{K}$ and filter $\psi : \mathbb{Z}^2 \to \mathbb{R}^K$
$$[f \star \psi](x) = \sum_{y \in \mathbb{Z}^2} \sum_{k} f_k(y)\, \psi_k(y - x).$$

$L_t f(y) = f(y - t)$ is the translation by $t$.
Then standard convolution achieves translation equivariance:

$$
[L_t f \star \psi](x) = \sum_y f(y - t)\, \psi(y - x)
\overset{y' = y - t}{=} \sum_{y'} f(y')\, \psi(y' - (x - t))
= [f \star \psi](x - t) = [L_t (f \star \psi)](x).
$$

If we take a global pooling, such as max or mean, we also have translation invariance, since $\max_x [L_t h](x) = \max_x h(x - t) = \max_x h(x)$.

So standard convolution achieves translation equivariance and invariance.
This example illustrates that (notebook, section 1). We take a random $32 \times 32$ RGB image $f$, a convolution layer with 8 random $5 \times 5$ filters and circular padding (so that no pixels are shifted out of the image), and $t = (5, -3)$:

| check | max abs difference |
|---|---|
| $[L_t f \star \psi] - L_t[f \star \psi]$ | 0.0 |
| $\max_x [L_t f \star \psi] - \max_x [f \star \psi]$ | 0.0 |
| $[L_r f \star \psi] - L_r[f \star \psi]$, $r$ = 90 degrees | 3.09 |

The last line shows that convolution is not rotation equivariant: the rotated image gives a different feature map than the rotated feature map, because the filter $\psi$ itself is not rotated.

## Cyclic group convolutions
Let $r \in C_4$, and the input be in image (function on $\mathbb{Z}^2$).
We would like to map the input to a function on $p4$:

$$[f \star \psi](x, r) = \sum_{y \in \mathbb{Z}^2} \sum_k f_k(y)\; \psi_k\big(r^{-1}(y - x)\big).$$

This achieves (90 degrees rotation) equivariance, for $g = (t, s) \in p4$:
$$[L_g f \star \psi](x, r) = [f \star \psi]\big(s^{-1}(x - t),\; s^{-1} r\big) = [L_g (f \star \psi)](x, r).$$

Layers after this take a function on $p4$ and return a function on $p4$.
This includes the filter $\psi$:

$$[f \star \psi](x, r) = \sum_{y \in \mathbb{Z}^2} \sum_{s \in C_4} \sum_k f_k(y, s)\; \psi_k\big(r^{-1}(y - x),\; r^{-1}s\big).$$

### Implementation

A feature map on $p4$ is stored as a tensor of shape `(B, C, n, H, W)`, where axis 2 is the rotation $r$.

- Lifting convolution (`LiftingConvolution`): the filter $\psi$ of shape `(C_out, C_in, k, k)` is rotated by $r \cdot 90$ degrees for $r = 0, \dots, 3$ (`torch.rot90`). The 4 rotated filters are stacked into one filter bank of $4 C_{out}$ filters, so the whole layer is one ordinary `conv2d`.
- Group convolution (`GroupConvolution`): the filter has shape `(C_out, C_in, n, k, k)`. For output rotation $r$ we need $\psi(r^{-1}(y - x), r^{-1}s)$: the spatial part is rotated by $r$, and $r^{-1}s$ is a cyclic shift of the rotation axis by $r$ (`torch.roll`). The input rotation axis is merged with the channels, so again the layer is one `conv2d` with $n C_{in}$ input channels.
- Pointwise nonlinearities (ReLU) and spatial max pooling applied to each rotation separately (`MaxPoolWrapper`) commute with the group action, so they keep equivariance.
- Invariant readout: a max over the rotation axis turns the $p4$ feature map into a rotation equivariant image, and a global max + mean over space then gives a vector that is invariant to rotations and translations.

The model (`GroupCNN`) is: lifting conv ($5 \times 5$) → ReLU → pool → group conv ($5 \times 5$) → ReLU → pool → max over rotations → max + mean over space → dropout → MLP (32 hidden units) → 10 classes.

Numerical check (notebook, section 2), with $[L_r F](x, s) = F(r^{-1}x, r^{-1}s)$ = `rot90` spatially + `roll` by one step on the rotation axis:

| layer | $\max \lvert \Phi(L_r f) - L_r \Phi(f) \rvert$ |
|---|---|
| lifting conv | $8 \cdot 10^{-7}$ |
| lifting conv + group conv | $1 \cdot 10^{-6}$ |

So the layers are equivariant up to floating point error.

### General group convolutions ($C_n$)

The same code works for any $n$ (`n` argument of the layers): the filter is rotated by $r \cdot 360/n$ degrees and the rotation axis has $n$ entries. For $n = 1, 2, 4$ the rotation is done exactly with `rot90`. For any other $n$ the rotated filter is computed with bilinear interpolation. Since rotating is linear in the filter, it is precomputed as a $k^2 \times k^2$ matrix $M_r$ (`rotation_matrix`), so that the rotated filter is $\mathrm{vec}(\psi) M_r$. A circular mask is put on the filters, otherwise the corners of the square filter would be cut off for some rotations and not for others. $n = 1$ gives an ordinary CNN with exactly the same layout, which we use as a baseline.

The key difference between $C_4$, $C_n$, and general group convolutions:
- Exact vs approximate equivariance: A pixel is a square, and $C_1$, $C_2$, and $C_4$ are a symmetry of this square. No information is lost here and the equivariance is exact. For other rotations, such as $C_8$, the rotated pixel lands between grid points, and the value has to be interpolated, which results in an only approximate equivariance.
- Cost: The number of parameters grow linearly in $n$. The computation grows quadratically in $n$ for group convolutions, since there are $n$ output rotations that each sum over $n$ input rotations.
- Discrete vs continuous: For continuous groups the sum over $G$ becomes an integral and the dimension becomes infinite. So it cannot be stored anymore with a finite orientation axis.

The table below (notebook, section 3) shows the relative change $\lVert \Phi(L_r f) - \Phi(f) \rVert / \lVert \Phi(f) \rVert$ of the output of untrained models for a batch of random $64 \times 64$ images. The channels are chosen so that the group models have about the same number of parameters (the standard CNN has a flatten + MLP head, so it has more).

| model | params | 90 degrees | 45 degrees |
|---|---|---|---|
| standard CNN | 729,322 | $1.9 \cdot 10^{-1}$ | $2.5 \cdot 10^{-1}$ |
| $C_1$ (64 channels) | 111,786 | $7.4 \cdot 10^{-2}$ | $2.9 \cdot 10^{-1}$ |
| $C_4$ (32 channels) | 107,274 | $4.5 \cdot 10^{-7}$ | $3.9 \cdot 10^{-1}$ |
| $C_8$ (23 channels) | 109,405 | $3.6 \cdot 10^{-7}$ | $1.5 \cdot 10^{-1}$ |

$C_4$ and $C_8$ are exactly invariant to 90 degree rotations (for $C_8$ this is two steps of 45 degrees). No model is exactly invariant to 45 degrees, since the image itself has to be interpolated and its corners are cut off. $C_8$ changes the least there, but for random weights this is only an indication.

## Experiments on EuroSAT

### Setup

- Data: EuroSAT RGB, 27,000 satellite images of $64 \times 64$ pixels in 10 land-use classes. Random 80/20 split (21,600 train, 5,400 test, seed 0), pixels normalised to $[-1, 1]$, no data augmentation.
- Models: standard CNN, $C_1$, $C_4$, $C_8$ (see the table above) and the steerable CNN (see below).
- Training: Adam, learning rate $10^{-3}$, batch size 128, 10 epochs, cross-entropy loss.
- Evaluation: accuracy on the test set, and on the test set rotated by 90, 180, 270 and 45 degrees. The models never see rotated images during training, so this measures how much invariance is built into the model.

Trained models are saved in `models/` and loaded from there when the notebook is run again.

### Results

Test accuracy (5,400 images) when the test set is rotated by the given angle. Training time is for 10 epochs on an Apple MPS GPU. The table is saved in `models/results.json`.

| model | params | train time (min) | 0 deg | 90 deg | 180 deg | 270 deg | 45 deg |
|---|---|---|---|---|---|---|---|
| standard CNN | 729,322 | 7 | 0.819 | 0.789 | 0.801 | 0.794 | 0.611 |
| $C_1$ | 111,786 | 15 | 0.828 | 0.822 | 0.826 | 0.821 | 0.573 |
| $C_4$ | 107,274 | 29 | 0.846 | 0.846 | 0.846 | 0.846 | 0.611 |
| $C_8$ | 109,405 | 58 | 0.850 | 0.850 | 0.850 | 0.850 | 0.512 |
| steerable | 26,830 | 40 | **0.854** | **0.854** | **0.854** | **0.854** | **0.623** |

![training loss](models/losses.png)

### Analysis

- Rotations by multiples of 90 degrees: $C_4$, $C_8$ and the steerable CNN have exactly the same accuracy for 0, 90, 180 and 270 degrees, as the theory predicts. The standard CNN loses 1.8 to 3.0 percentage points on rotated images. $C_1$ loses only 0.2 to 0.7 points: it has the same max + mean pooling over space as the group models, and EuroSAT textures (fields, forest, water) look similar in every direction, so it is already fairly robust without being invariant.
- Accuracy on upright images: the equivariant models are also better on the normal test set (84.6% for $C_4$, 85.0% for $C_8$, 85.4% for steerable, against 82.8% for $C_1$ and 81.9% for the standard CNN). $C_1$ and $C_4$ have the same layout and the same number of parameters, so the 1.8 point gain comes from sharing the filters over rotations. The steerable CNN gets the best accuracy with 4 times fewer parameters than the group CNNs and 27 times fewer than the standard CNN. These are single runs with one seed; the sampling error of an accuracy on 5,400 images is about 0.5 points, so the differences between $C_4$, $C_8$ and steerable are not significant.
- Overfitting: the standard CNN reaches the lowest training loss (0.39) but the lowest test accuracy, while the group models have a higher training loss (0.55 to 0.60) and a higher test accuracy. Building in the symmetry works as a regulariser: the model cannot use the orientation of the image, so it cannot fit on it.
- Rotations by 45 degrees: all models drop to 51% to 62%. Rotating a square image by 45 degrees moves the corners out of the image, so about 17% of the pixels become black, and the rest is interpolated. These images are unlike anything in the training set, for every model. Surprisingly $C_8$, which is built for 45 degree rotations, does worst (51%). We have not found the cause; a possible explanation is that the black corners create strong straight edges at 45 degrees, which $C_8$ is designed to detect in every orientation. A test where the corners are filled differently (e.g. by reflection) would separate the effect of the corners from the effect of the rotation.
- Cost: per epoch, $C_4$ is 4 times and $C_8$ 8 times slower than the standard CNN, and the steerable CNN 5.5 times. This is the quadratic cost in $n$ of the group convolution.
- The absolute accuracies (82% to 85%) are well below the ~98% reported in the EuroSAT paper with large pretrained CNNs. Our models have only two convolution layers, are trained for 10 epochs and use no data augmentation; the aim here is the comparison between the models, not the best possible accuracy.

## Deep Convolutional GAN with G-CNNs

We compare a standard DCGAN with a DCGAN that is built from $C_4$ group convolutions, trained on EuroSAT resized to $32 \times 32$.

- Standard DCGAN (`StandardGenerator`, `StandardDiscriminator`): transposed convolutions $1 \to 4 \to 8 \to 16 \to 32$ with BatchNorm and ReLU in the generator, strided convolutions with LeakyReLU in the discriminator.
- Group generator (`GroupGenerator`): the latent $z$ is itself a $p4$ feature map of shape `(nz, 4, 4, 4)` with i.i.d. Gaussian entries, so its distribution is invariant to $L_r$. Every layer (group conv, nearest neighbour upsampling, BatchNorm shared over the rotation axis, ReLU) is equivariant, so $G(L_r z) = L_r G(z)$. At the end we average over the rotation axis to get an image. Together this means that the distribution of generated images is invariant to 90 degree rotations, just like the distribution of satellite images.
- Group discriminator (`GroupDiscriminator`): lifting conv and group convs, then a max over rotations and a mean over space, so $D(L_r x) = D(x)$.

Checks (notebook, section 5, forward passes only):

| check | max abs error |
|---|---|
| $G(L_r z) - L_r G(z)$, train mode BatchNorm | $1.6 \cdot 10^{-6}$ |
| $G(L_r z) - L_r G(z)$, eval mode BatchNorm | $1.4 \cdot 10^{-7}$ |
| $D(L_r x) - D(x)$, 90/180/270 degrees | $3.7 \cdot 10^{-8}$ |

Both GANs are trained with Adam (learning rate $2 \cdot 10^{-4}$, $\beta_1 = 0.5$), batch size 64, for 5 epochs. The group GAN has fewer parameters (G 673k, D 578k) than the standard one (G 921k, D 663k). Samples of every epoch are saved in `models/gan_samples/`.

Samples after 5 epochs (the same latent vectors for every epoch):

| standard DCGAN | group DCGAN |
|---|---|
| ![standard](models/gan_samples/standard/epoch_5.png) | ![group](models/gan_samples/group/epoch_5.png) |

| | training time | loss D (epoch 1 → 5) | loss G (epoch 1 → 5) |
|---|---|---|---|
| standard | 6 min | 0.92 → 1.32 | 1.13 → 1.12 |
| group | 106 min | 0.40 → 0.13 | 2.01 → 4.24 |

(The losses are of the last batch of each epoch, so they are noisy.)

- The standard DCGAN shows the typical checkerboard pattern of transposed convolutions and grainy white noise. The group DCGAN uses nearest neighbour upsampling followed by convolution, and its samples are smoother and have no checkerboard pattern. They show textures like fields, coast lines and clouds in all orientations.
- Both GANs produce blurry images that are clearly not real satellite images after 5 epochs. We did not compute a quantitative measure such as FID, so the comparison is only visual.
- In the group GAN the discriminator wins: its loss goes to 0.13 and the generator loss rises to 4.2. So the generator gets weaker gradients, and longer training would probably not help much without rebalancing (e.g. a smaller discriminator or a lower discriminator learning rate). The standard GAN is more balanced.
- The group GAN is 19 times slower to train, because every layer of both networks is a group convolution with 4 rotations.

## Steerable Convolutions

A $C_n$ group convolution stores one feature map per rotation, which is impossible for the continuous group $SO(2)$. Steerable CNNs instead store features as fields that transform under a representation $\rho$ of $SO(2)$. We use the irreducible representations with frequency $m$:
- $m = 0$: a scalar, which does not change under rotation,
- $m \geq 1$: a 2-vector that is rotated by the angle $m\theta$ when the image is rotated by $\theta$.

A convolution from a field of type $\rho_{in}$ to a field of type $\rho_{out}$ is equivariant for every angle if and only if the kernel satisfies
$$K(R_\theta y) = \rho_{out}(\theta)\, K(y)\, \rho_{in}(\theta)^{-1} \quad \forall \theta, y.$$
The solutions are circular harmonics $\tau(|y|)\, e^{i s \phi(y)}$ with $s = m_{out} \pm m_{in}$ and a free radial profile $\tau$. In `SteerableConv2d` the radial profiles are Gaussian rings, and only their coefficients are learned. So the kernel is a fixed basis times learned weights, and it is equivariant by construction for all angles. As nonlinearity we use a ReLU on scalars and a norm gate on vectors, $v \mapsto v\, \sigma(\lVert v \rVert + b)$, which is equivariant because $\lVert v \rVert$ is invariant. The readout uses the scalars and the norms of the vectors, pooled over space (mean and max), which are invariant.

The model (`SteerableCNN`) has two steerable conv layers ($5 \times 5$) with field types $32 \times (m{=}0) + 16 \times (m{=}1) + 8 \times (m{=}2)$ and $48 \times (m{=}0) + 24 \times (m{=}1) + 12 \times (m{=}2) + 8 \times (m{=}3)$, each followed by the norm gate and $2 \times 2$ average pooling, and a linear classifier (26,830 parameters).

Checks (notebook, section 6):
- Kernel constraint for $m_{in}, m_{out} \in \{0, \dots, 3\}$ and 4 arbitrary angles: max error $2.7 \cdot 10^{-15}$.
- Rotating the input by 90 degrees rotates the feature maps (grid and fields): max error $3.8 \cdot 10^{-5}$. The invariant readout changes by at most $3.1 \cdot 10^{-5}$.
- Relative change of the invariant features when the input is rotated by an arbitrary angle (divided by the typical difference between two different images, average over 5 random initialisations; lower is more invariant):

| angle | 15 | 30 | 45 | 60 | 90 | 137 |
|---|---|---|---|---|---|---|
| steerable | 0.233 | 0.263 | 0.270 | 0.286 | 0.000 | 0.272 |
| plain CNN | 0.372 | 0.469 | 0.526 | 0.561 | 0.575 | 0.559 |

For angles that are not a multiple of 90 degrees the steerable CNN is not exactly invariant, because the input and the kernels live on a pixel grid. It is however clearly more invariant than a plain CNN for every angle. Its accuracy on EuroSAT is in the results table above.

## AI disclosure

An AI assistant (Claude, by Anthropic) was used in this project to help write, debug and restructure the code, to run the experiments, and to draft and edit parts of this report, including the description of the implementation and the analysis of the results. All results were produced by the code in this repository. The author has reviewed the content and takes responsibility for it.

## References

- T. Cohen, M. Welling. *Group Equivariant Convolutional Networks.* ICML 2016. https://arxiv.org/abs/1602.07576
- T. Cohen, M. Welling. *Steerable CNNs.* ICLR 2017.
- M. Weiler, G. Cesa. *General E(2)-Equivariant Steerable CNNs.* NeurIPS 2019.
- D. Worrall, S. Garbin, D. Turmukhambetov, G. Brostow. *Harmonic Networks: Deep Translation and Rotation Equivariance.* CVPR 2017.
- P. Helber, B. Bischke, A. Dengel, D. Borth. *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE JSTARS, 2019.
- A. Radford, L. Metz, S. Chintala. *Unsupervised Representation Learning with Deep Convolutional GANs.* ICLR 2016.
- UvA, An Introduction to Group Equivariant Deep Learning. https://uvagedl.github.io/
- UvA DL tutorial, Regular group convolutions. https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/DL2/Geometric_deep_learning/tutorial1_regular_group_convolutions.html
