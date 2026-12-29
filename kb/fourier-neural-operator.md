---
name: Fourier neural operator
aliases: [FNO, Fourier Neural Operator, AFNO, Adaptive Fourier Neural Operator, FourCastNet]
authors: [Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, et al.]
organization: [California Institute of Technology, Purdue University]
published: 2020-10-18
venue: ICLR 2021
field: science
fields: [vision/classification, vision/segmentation, time-series]
tags: [neural-operator, fourier, spectral, pde, fft, resolution-invariant, token-mixer, weather]
parameters:
  FNO-2D (Navier-Stokes, width 20, 8 modes): 414.4K
  FNO-3D (Navier-Stokes, width 20, 8 modes): 6.56M
  FourCastNet (AFNO, width 768, 12 layers, patch 8): 74.7M
  AFNO ViT-B/4 (ImageNet): 87M
compute:
  AFNO ViT-B/4: 257.2 GFLOPs @ 224²
  AFNO ViT-S/4: 15.3 GFLOPs @ 224²
license: MIT (FNO), CC BY-NC-SA 4.0 (AFNO), BSD-3-Clause (FourCastNet)
sinnd: faithful
---

# Fourier neural operator

The Fourier neural operator (FNO) learns mappings between function spaces by parameterizing the
kernel of an integral operator directly in Fourier space. Each Fourier layer takes a DFT,
multiplies the retained low-frequency modes by learned complex channel-mixing weights, inverts
the DFT and adds a pointwise linear skip. Because the weights belong to Fourier modes rather
than grid points, one trained model can be evaluated on a finer grid than it was trained on
(zero-shot super-resolution), and it solves families of PDEs orders of magnitude faster than
classical numerical solvers. The same frequency-domain mixer was adapted as AFNO for vision
transformers and as the backbone of FourCastNet for global weather forecasting.

## Purpose and applications

A classical numerical solver for a parametric PDE family must be run once per parameter, and
finite-element or finite-difference solvers trade accuracy against mesh resolution. A neural
operator instead learns the solution operator itself from pairs of input and output functions.
The first neural operators discretized the kernel integral with graph convolutions on a mesh.
FNO replaces that integral by a convolution, `K u(x) = ∫ κ(x - y) u(y) dy`, which the
convolution theorem turns into pointwise multiplication in Fourier space. With an FFT this
gives each layer a global receptive field in `O(n log n)` time, and with a fixed set of
retained modes the learned weights do not depend on the grid spacing.

FNO was introduced for Burgers' equation, Darcy flow and the 2D Navier-Stokes equation in
vorticity form, where it learns either one time step (FNO-2D, recurrent in time) or a whole
space-time trajectory (FNO-3D). It is used as a fast differentiable surrogate for PDE
simulation, design optimization and Bayesian inverse problems (the paper replaces a 2.2 s
pseudo-spectral solve per MCMC step by a 0.005 s FNO evaluation). The frequency-domain token
mixer derived from it, AFNO, is used in vision transformers for classification, inpainting and
segmentation; FourCastNet applies AFNO to global 0.25° weather forecasting and ensemble
generation.

## Key innovations

- **Fourier integral operator with truncated modes** (§3, Eqs. 3-5): replace the kernel
  integral by `F^{-1}(R · F u)`. `R` is a complex tensor of size `dv × dv × s1 × ... × sd`,
  but only `kmax,j` modes per spatial axis are parameterized: the FNO implementation keeps the
  low-frequency corners (positive and negative rows, non-negative columns) and zeroes the rest.
  The layer costs `O(n log n)` with an FFT, uses 414,517 parameters for the 2D Navier-Stokes
  model of Table 1, and works in 1-D, 2-D and 3-D.
- **Resolution invariance and zero-shot super-resolution** (§2, §5.4): the parameters are
  attached to Fourier bases `e^{2πi<x,k>}` that are defined on the continuous domain, not to
  grid points. Evaluating a model trained on 64 × 64 Navier-Stokes data on 256 × 256 changes
  only the DFT size; the paper shows the same error across resolutions and trains FNO-3D on
  64 × 64 × 20 data to predict 256 × 256 × 80 trajectories without seeing the finer grid. It
  is the only model of the Navier-Stokes benchmark that can do this.
- **Local linear skip for non-periodic domains** (§4, §5.3): each Fourier layer is
  `(K + W) u`, where `W` is a learned pointwise linear map (a 1 × 1 convolution with bias).
  The skip supplies local features and keeps non-periodic boundary conditions meaningful even
  though the FFT assumes a torus. Nonlinearities between layers also recover frequencies that
  the spectral path truncates: for Navier-Stokes at `ν = 1e-3`, truncating the output at 20
  modes alone gives about 2% error, while FNO with 12 parameterized modes reaches ≤1%.
- **Recurrent 2D and space-time 3D variants** (§5.3): FNO-2D maps the previous 10 vorticity
  fields and two coordinate channels to the next field and is applied repeatedly to reach any
  time; FNO-3D applies 3-D Fourier layers over `x, y, t` and maps 10 initial fields to 40 future
  fields in one shot. FNO-3D is more expressive and wins with enough data (0.0086 error at
  `ν = 1e-3`, 6,558,537 parameters), while FNO-2D wins when the training set is small.

## Architecture

Reference variant: FNO-2D for the Navier-Stokes equation of §5.3 and Table 1, with width 20,
four Fourier layers and 8 modes per spatial axis. The input is 10 previous vorticity fields on
a 64 × 64 grid; the official code appends the `x` and `y` grid coordinates in `[0, 1]`.
The official `fourier_2d_time.py` uses NHWC tensors and `nn.Linear`; the SiNND block keeps the
same computation in NCHW with 1 × 1 convolutions. The paper says the layers use ReLU and batch
normalization, but the released code applies GELU and never calls the BatchNorm modules it
constructs.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 10 previous vorticity fields on a 64 × 64 grid | `[N, 10, 64, 64]` |
| Grid concat | linear `x` over rows and `y` over columns in `[0, 1]` | `[N, 12, 64, 64]` |
| Lift | Linear 12 → 20, folded to a 1 × 1 convolution | `[N, 20, 64, 64]` |
| Fourier layers 1-3 | spectral convolution + 1 × 1 convolution `W`, then GELU | `[N, 20, 64, 64]` |
| Fourier layer 4 | spectral convolution + 1 × 1 convolution `W`, no activation | `[N, 20, 64, 64]` |
| Projection | 1 × 1 convolution 20 → 128, GELU, 1 × 1 convolution 128 → 1 | `[N, 1, 64, 64]` |

A Fourier layer computes `u' = (K + W)u`. `K` applies `rfft2` to the `x, y` axes, multiplies
the retained `modes1 × modes2` block of columns `0..modes2-1` and rows `0..modes1-1` by
`weights1`, and the last `modes1` rows (negative `k1`) by `weights2`; all other frequencies are
zero, and `irfft2` returns to the grid. `weights1` and `weights2` are complex tensors of shape
`[C, out, modes1, modes2]`; in 3-D there are four such tensors for the sign combinations of
the first two axes, with positive frequencies only along the third. `W` is the 1 × 1
convolution with bias. Four layers are stacked; GELU follows the first three, and the final
layer feeds the two-layer projection network with a GELU between its two 1 × 1 convolutions.

AFNO keeps the same `DFT → mode mixing → IDFT + residual` structure but turns each mode's full
complex channel matrix into a block-diagonal complex two-layer MLP shared by every mode (8
blocks of `d / 8` channels, ReLU between the layers, `hidden_size_factor = 1`), normalizes the
FFT by `1 / sqrt(HW)`, and applies soft-thresholding `S_λ(x) = sign(x) max(|x| - λ, 0)` with
`λ = 0.01` after the MLP. It sits in a pre-LayerNorm ViT block with an extra residual
(`double_skip`) around the filter. FourCastNet embeds 8 × 8 patches of 20 ERA5 variables at
720 × 1440 into 768 channels (90 × 180 = 16,200 tokens), adds a learned position embedding,
runs 12 such blocks with 8 AFNO frequency blocks and a GELU MLP ratio of 4, and linearly
decodes each token to an 8 × 8 × 20 patch for the next 6-hour step.

## Features

- **Grid inputs, arbitrary resolution:** fields on regular 1-D, 2-D or 3-D grids; a trained
  model can be evaluated on a different grid size without retraining, including space-time
  super-resolution for the 3-D variant.
- **Small and fast:** FNO-2D has 414K parameters for width 20 and 8 modes, versus 25M for the
  U-Net and 7.45M for TF-Net baselines; the Fourier layer is `O(n log n)` with FFTs and the
  paper measures 0.005 s per 256 × 256 inference against 2.2 s for the pseudo-spectral solver.
- **Boundary and high-frequency limits:** the spectral path assumes periodicity on the grid;
  the pointwise `W` path and padding (used for non-periodic Darcy flow) compensate, and
  activations let a small retained mode set represent finer output frequencies.
- **AFNO token mixer:** quasi-linear in sequence length (`O(N d² / k + N d log N)` per layer
  with `k` blocks), parameter count `O(1)` in the resolution, linear memory in token count;
  tested up to 65k tokens on Cityscapes and at 224 × 224 ImageNet.
- **FourCastNet:** 20 prognostic ERA5 variables (surface winds, 2 m temperature, surface
  pressure, mean sea-level pressure, upper-air temperature/wind/geopotential/humidity, total
  column water vapor), 6-hour autoregressive steps, a second AFNO model for total precipitation
  with a periodic 3 × 3 convolution and ReLU, and batched 100-member ensembles on one
  4-GPU node. Weights are distributed as `nvidia/fourcastnet1` (Modulus `.mdlus` checkpoint
  with global means and standard deviations).
- **Implementation scope:** every feature is per-grid, not per-token attention; no physical
  constraints are imposed at inference, and the official FNO repository provides training and
  data-generation scripts rather than one packaged pre-trained model.

## Compute and data

- **Training data:** Burgers' initial conditions `u0 ~ N(0, 625(-Δ + 25I)^-2)` on the torus,
  solved by split-step Fourier on an 8192-point mesh; Darcy coefficients
  `a ~ ψ# N(0, (-Δ + 9I)^-2)` with zero Neumann boundary conditions, solved by finite
  differences on 421 × 421; Navier-Stokes vorticity from
  `N(0, 7^(3/2)(-Δ + 49I)^(-2.5))` solved by a 256 × 256 pseudo-spectral scheme (Crank-Nicolson
  with `Δt = 1e-4`, recorded every unit time) and downsampled to 64 × 64. The default sets are
  1,000 training and 200 test instances; Navier-Stokes at `ν = 1e-4` uses 10,000 training
  instances.
- **Training cost:** Adam with learning rate `1e-3` halved every 100 epochs for 500 epochs on
  a single 16 GB V100; batch size 20 in `fourier_2d_time.py`. AFNO is pre-trained on
  ImageNet-1K (1.28M images, 224 × 224, 300 epochs in the appendix recipe). FourCastNet trains
  on 54,020 ERA5 samples (1979-2015; 2,920 validation samples for 2016-2017) with global batch
  64 and cosine schedules: 80 pre-training epochs at `5e-4`, 50 two-step fine-tuning epochs at
  `1e-4`, and 25 epochs for the precipitation model at `2.5e-4`; the paper reports about 16
  hours on 64 A100 GPUs.
- **Results:** FNO reaches relative L2 0.0149 on Burgers at `s = 256` and 0.0139 at `s = 8192`
  (FCN degrades from 0.0958 to 0.3238), and 0.0108 on Darcy at `s = 85` and 0.0098 at
  `s = 421`. On Navier-Stokes (64 × 64, Table 1), FNO-3D has errors 0.0086 (`ν = 1e-3`,
  `T = 50`) and 0.0820 (`ν = 1e-4`, `N = 10000`), and FNO-2D has 0.0128 and 0.1559 (lowest for
  the under-sampled `ν = 1e-4, N = 1000` and `ν = 1e-5, N = 1000` settings, where every method
  is above 15% error). One 256 × 256 instance takes 0.005 s versus 2.2 s for the solver.
  AFNO with ViT-B/4 reaches 27.05 dB PSNR and 0.931 SSIM on ImageNet inpainting at 257.2
  GFLOPs (self-attention: 27.06 dB and 0.931 SSIM at 357.2 GFLOPs); ViT-S/4 reaches 80.89%
  top-1 on ImageNet at 15.3 GFLOPs, SegFormer-B3/4 with AFNO reaches 80.9 mIoU on Cityscapes at
  1024 × 1024 (80.4 keeping 25% of the modes). FourCastNet matches IFS at short lead times for
  large-scale variables and outperforms it for small-scale variables such as precipitation,
  generates a week-long forecast in under 2 seconds, and computes a 100-member 24-hour ensemble
  in 7 node-seconds (8 kJ) on one 4 × A100 node versus an estimated 984,000 node-seconds
  (271 MJ) for IFS.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FNO-3D | 2020 | 3-D Fourier layers over space and time; 10 initial fields to 40 future fields; four complex weight cubes per layer; 6,558,537 parameters and space-time zero-shot super-resolution | — |
| AFNO | 2021 | FNO as a ViT token mixer: block-diagonal complex MLP shared across frequency tokens, ReLU, soft-shrink 0.01, orthonormal FFT; resolves resolution with `O(N log N)` mixing | — |
| GFNet | 2021 | elementwise (diagonal) learned frequency filter in a vision transformer; special case of FNO with block size 1, no channel mixing | — |
| FourCastNet | 2022 | AFNO ViT for global weather forecasting: 20 ERA5 fields at 720 × 1440, patch 8, width 768, 12 layers, 8 AFNO blocks, soft-shrink 0.01, 6-hour autoregressive forecasts; 74.7M backbone parameters | — |
| F-FNO / U-FNO / Geo-FNO | 2021-2022 | factorized spectral weights, U-Net augmentation and geometry-aware coordinate transforms for non-rectangular domains | — |

## Lineage

- **Predecessors:** [DeepONet](deeponet.md) (another operator-learning family, learning branch
  and trunk networks from function samples), the graph and multipole neural operators (GNO,
  MGNO, 2020) that integrate kernels in physical space with Nyström sampling, and classical
  spectral methods for periodic PDEs.
- **Successors:** AFNO (2021), FourCastNet (2022) and the FNO variants F-FNO (2021), U-FNO
  (2021), Geo-FNO (2022) and GINO (2023); the `neuraloperator` library gathers the official
  implementation. [FNet](fnet.md) (2021) is a parallel line that uses fixed Fourier mixing in
  language encoders with no learned spectral weights.

## Strengths and weaknesses

### Strengths

- Resolution-invariant: trains on one grid and evaluates on another, including space-time
  super-resolution, because parameters live on Fourier modes rather than pixels or tokens.
- Accurate on turbulent PDE data with low parameter counts: FNO-2D has 414K parameters and
  reaches 0.0128 error on Navier-Stokes at `ν = 1e-3`; FNO-3D reaches 0.0086; both beat
  U-Net, TF-Net and ResNet; on Burgers and Darcy the error does not grow with resolution.
- Fast and differentiable: `O(n log n)` FFT layers give 0.005 s inference on 256 × 256 grids,
  making MCMC and gradient-based optimization practical.
- AFNO keeps the global mixing and resolution invariance while making parameters independent of
  grid size; FourCastNet turns that into an operational-speed global weather surrogate that
  runs large ensembles on a single node.

### Weaknesses

- The Fourier transform assumes a periodic grid; non-periodic boundaries rely on the local `W`
  skip or padding, and irregular geometries need Geo-FNO/GINO or other coordinate transforms.
- Truncating to a fixed low-frequency block limits what the linear spectral path can represent;
  fine details are left to activations, and high-frequency or discontinuous fields (the
  motivation for AFNO's soft-thresholding) degrade the plain FNO.
- FNO-2D is recurrent in time and accumulates rollout error, while FNO-3D is tied to a fixed
  space-time horizon and output discretization; the paper observes the trade-off at low data.
- The paper and the released code disagree in details: the paper describes ReLU activations and
  batch normalization and gives `kmax,j = 12`, `dv = 32` for 2-D problems, while the code uses
  GELU, constructs BatchNorm modules it never calls, and ships `modes = 12, width = 20` in the
  2-D script although Table 1 counts `modes = 8`.
- FourCastNet lags behind IFS at lead times up to a week for the large-scale variables and has
  no physical constraints or conservation laws; its 720 × 1440 model uses about 10 GB at batch
  size 1, and its ensemble perturbs the initial condition with scaled Gaussian noise
  (`σ = 0.3`), which the paper itself calls a candidate for something more nuanced.

## SiNND

```sinnd
import std.nn

layer SpectralModes(spec: [N, C, M1, M2, 2]; out: int) -> (y: [N, out, M1, M2, 2]) {
    """
    Complex `C x out` weight of one block of Fourier modes, applied at every mode
    (`einsum("bixy,ioxy->boxy")` of the official `compl_mul2d`). The last dim holds the real
    and the imaginary part.
    """
    param weights_re: [C, out, M1, M2]
    param weights_im: [C, out, M1, M2]
    re = Rearrange(spec[..., 0], [N, C, M1, M2], [M1, M2, N, C])
    im = Rearrange(spec[..., 1], [N, C, M1, M2], [M1, M2, N, C])
    w_re = Rearrange(weights_re, [C, out, M1, M2], [M1, M2, C, out])
    w_im = Rearrange(weights_im, [C, out, M1, M2], [M1, M2, C, out])
    y = Stack(Rearrange(re * w_re - im * w_im, [M1, M2, N, out], [N, out, M1, M2]),
              Rearrange(re * w_im + im * w_re, [M1, M2, N, out], [N, out, M1, M2]),
              axis=-1)
}

layer SpectralConv2D(x: [N, C, H, W]; out: int, modes1: int, modes2: int)
    -> (y: [N, out, H, W]) {
    """
    Two-dimensional Fourier integral operator of the FNO: the 2-D transform of the official
    `SpectralConv2d_fast` (`rfft2`), a complex weight on the lowest `modes1` x `modes2`
    frequencies of the first and of the last `modes1` rows, zeros elsewhere, and `irfft2`
    back. The two row blocks have their own weights (`weights1`, `weights2`).
    """
    assert modes1 > 0 && 2 * modes1 < H, "`modes1` must keep the two row blocks disjoint"
    assert modes2 > 0 && modes2 <= W ÷ 2 + 1, "`modes2` must fit the nonnegative frequencies"
    let bins = W ÷ 2 + 1
    columns = DFT(Unsqueeze(x, axis=-1), axis=3, onesided=true)        # [N, C, H, bins, 2]
    spec = DFT(columns, axis=2)                                        # rows, full transform
    low = SpectralModes(spec[:, :, 0:modes1, 0:modes2, :]; out)
    high = SpectralModes(spec[:, :, -modes1:end, 0:modes2, :]; out)
    rows = Concat(low, zeros(shape=[N, out, H - 2modes1, modes2, 2]), high, axis=2)
    kept = Concat(rows, zeros(shape=[N, out, H, bins - modes2, 2]), axis=3)
    back = DFT(kept, axis=2, inverse=true)
    y = IRFFT(back[..., 0], back[..., 1], axis=3, length=W)
}

layer FourierLayer(x: [N, C, H, W]; modes1: int, modes2: int) -> (y: [N, C, H, W]) {
    """
    Fourier layer of Eq. (2) and (4): the spectral convolution `K` plus the learned local
    linear transform `W` (a 1x1 convolution), without activation.
    """
    spectral = SpectralConv2D(x; out=C, modes1, modes2)
    local = Conv(x; out=C, kernel=1)
    y = spectral + local
}

model FourierNeuralOperator(x: [N, 10, height, width];
                            channels: int = 20, modes1: int = 8, modes2: int = 8,
                            height: int = 64, width: int = 64)
    -> (y: [N, 1, height, width]) {
    """
    FNO-2d for the Navier-Stokes equation of Table 1 and `fourier_2d_time.py`: the 10
    previous vorticity fields and the `x`, `y` coordinates in `[0, 1]` are lifted to
    `channels` channels, passed through four Fourier layers (GELU after the first three),
    and projected back to the next vorticity field. The recurrence that feeds the prediction
    back as the newest input field is the training and evaluation loop, not part of the
    network.
    """
    rows = arange(height, step=1.0) / (height - 1)
    cols = arange(width, step=1.0) / (width - 1)
    grid_x = Expand(Rearrange(rows, [height], [1, 1, height, 1]), [N, 1, height, width])
    grid_y = Expand(Rearrange(cols, [width], [1, 1, 1, width]), [N, 1, height, width])
    h = Conv(Concat(x, grid_x, grid_y, axis=1), out=channels, kernel=1)
    h = GELU(FourierLayer(h; modes1, modes2))
    h = GELU(FourierLayer(h; modes1, modes2))
    h = GELU(FourierLayer(h; modes1, modes2))
    h = FourierLayer(h; modes1, modes2)
    h = GELU(Conv(h, out=128, kernel=1))
    y = Conv(h, out=1, kernel=1)
}
```

- **Fidelity:** faithful to the FNO-2D Navier-Stokes reference of Table 1 and
  `fourier_2d_time.py`: width 20, 8 × 8 modes, four Fourier layers, GELU after the first three
  and the projection 20 → 128 → 1. The block has 414,357 parameters: 260 in the lift, four
  layers of 102,820 (4 × 20 × 20 × 8 × 8 = 102,400 spectral plus 420 for the 1 × 1
  convolution), 2,688 in the first projection and 129 in the second. Table 1 reports 414,517
  for FNO-2D: the 160 extra parameters are four `BatchNorm2d` modules (`bn0`..`bn3`) that the
  official code constructs but never calls in `forward`. The paper trains *"with the ReLU
  activation as well as batch normalization"* and states `kmax,j = 12`, `dv = 32` for its 2-D
  problems, but the released code uses GELU, no normalization and other sizes, and only
  `modes = 8, width = 20` reproduces Table 1 (414,517 with the unused BatchNorms, 414,357
  without); the shipped `fourier_2d_time.py` sets `modes = 12, width = 20` (926,517 with them),
  while `fourier_3d.py` ships `modes = 8, width = 20`, whose 6,558,537 parameters with four
  unused `BatchNorm3d` modules are exactly Table 1's FNO-3D count.
- **Left out:** the four unused BatchNorms, the NHWC layout (the block is NCHW, so `fc0`,
  `fc1` and `fc2` are equivalent 1 × 1 convolutions), the commented-out padding of
  `fourier_2d_time.py`, the time recurrence that feeds a prediction back as the newest input
  field, the training loop and data generation, and the AFNO and FourCastNet variants.
  `grid_x` runs over rows and `grid_y` over columns, as official `get_grid` does.
- **Fourier layer:** `SpectralConv2D` is the one-sided 2-D transform of `torch.fft.rfft2`
  (std `DFT` along the columns with `onesided`, then a full `DFT` along the rows), the complex
  weight of the first and of the last `modes1` rows over the first `modes2` columns, zeros
  elsewhere by two `Concat`s, and `irfft2` as the inverse `DFT` along the rows followed by
  std `IRFFT` along the columns, which contributes the `1 / (H W)` of the inverse transform and
  the conjugate weighting of the dropped columns. The complex weights are two real
  `[C, out, modes1, modes2]` parameters per row block. Two assertions keep the row blocks
  disjoint (`2 * modes1 < H`, so the maximum `modes1 = H / 2` of the official code is not
  expressible) and `modes2` within the one-sided columns.
- **Std ops:** `DFT`, `IRFFT`, `Conv` (1 × 1, with bias), `GELU` (exact), `Rearrange`,
  `Unsqueeze`, `Stack`, `Concat`, `Expand`, `arange`, `zeros`, `*` (matmul).
- **Local layers:** `SpectralModes` (the complex channel weight of one block of modes),
  `SpectralConv2D` (the truncated 2-D Fourier integral operator) and `FourierLayer` (spectral
  path plus the learned 1 × 1 convolution).
- **ONNX:** exports with `sinnd-onnx` at the default opset 23 / IR 11 and passes
  `onnx.checker`; the import back passes `sinnd-check`. The graph has 320 nodes and 30
  initializers, input `x [N, 10, 64, 64]`, output `y [N, 1, 64, 64]`. Ops: `Transpose` 48,
  `Slice` 36, `MatMul` 32, `Unsqueeze` 28, `Squeeze` 28, `Constant` 27, `Concat` 24, `DFT` 16,
  `Add` 12, `Sub` 8, `ConstantOfShape` 8, `Equal` 8, `Mul` 8, `Conv` 7, `Range` 6, `Reshape` 6,
  `Or` 4, `Where` 4, `Gelu` 4, `Div` 2, `Expand` 2, `Shape` 1, `Gather` 1.
- **Numeric check:** no weights are released, so the export filled with fan-in scaled random
  weights was compared in onnxruntime with a PyTorch transcription of the official
  `FNO2d`/`SpectralConv2d_fast` (float32, the four BatchNorms left out as in `forward`). The
  outputs agree to at most 1.1e-6 absolute over two seeds and batch sizes 1 and 3 on the
  default 64 × 64 model with 8 × 8 modes, and the same holds for a 16 × 16 model with 4 × 9
  modes, whose columns include the Nyquist frequency, and for an odd 17 × 15 grid with
  3 × 5 modes.

## References

- **Paper:** Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik
  Bhattacharya, Andrew Stuart, Anima Anandkumar, "Fourier Neural Operator for Parametric
  Partial Differential Equations", ICLR 2021. <https://arxiv.org/abs/2010.08895>
- **Code:** <https://github.com/neuraloperator/neuraloperator> (MIT, current unified library)
  and <https://github.com/zongyi-li/fourier_neural_operator> (original code and data
  generation, MIT).
- **Reference implementation:** FourCastNet weights and configuration on Hugging Face,
  <https://huggingface.co/nvidia/fourcastnet1>.
- **Further reading:** John Guibas, Morteza Mardani, Zongyi Li, Andrew Tao, Anima Anandkumar,
  Bryan Catanzaro, "Adaptive Fourier Neural Operators: Efficient Token Mixers for
  Transformers", ICLR 2022, <https://arxiv.org/abs/2111.13587>; Jaideep Pathak et al.,
  "FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier
  Neural Operators", arXiv 2022, <https://arxiv.org/abs/2202.11214>.
