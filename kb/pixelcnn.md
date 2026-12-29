---
name: PixelCNN
aliases: [PixelRNN, Gated PixelCNN, Conditional PixelCNN, PixelCNN++]
authors: [Aäron van den Oord, Nal Kalchbrenner, Koray Kavukcuoglu]
organization: [Google DeepMind]
published: 2016-01-25
venue: ICML 2016
field: generative/image
fields: [vision/restoration]
tags: [autoregressive, likelihood, masked-convolution, gated-activation, causal-convolution, discretized-logistic-mixture, cnn]
parameters:
  PixelCNN++ (CIFAR-10, 160 filters, code default): 53.7M
  PixelCNN++ (192 filters, paper setting): 77.2M
compute:
  PixelCNN++ (160 filters): 24.4 GMACs @ 32² (one likelihood pass)
license: MIT and Apache-2.0 (PixelCNN++ code)
sinnd: faithful
---

# PixelCNN

An autoregressive image model: the joint distribution of the pixels is factorized in raster order,
`p(x) = Π p(x_i | x_<i)`, and every conditional is computed by a convolutional network whose
receptive field is restricted to the pixels above and to the left. All conditionals are evaluated
in one parallel pass at training time, giving exact log-likelihoods; sampling is sequential, one
pixel at a time. PixelCNN and PixelRNN (2016) set the likelihood state of the art on natural
images and became the standard autoregressive decoder and prior (VQ-VAE, WaveNet's 1-D sibling).

## Purpose and applications

Built for density estimation of natural images with tractable, exact likelihoods (measured in
bits per dimension), and for image generation and completion. Used as conditional decoders
(class labels, embeddings), as priors over discrete latents (VQ-VAE, VQ-VAE-2), for lossless
compression, image completion and out-of-distribution scoring; the masked/causal convolution idea
carried over to audio (WaveNet), video (Video Pixel Networks) and autoregressive transformers.

## Key innovations

- **Masked convolutions** (PixelCNN): a 7x7 type-A mask in the first layer (the current pixel
  hidden) and type-B masks after it keep the network causal without recurrence, so the
  likelihood of a whole image is one forward pass; the 256 values of each sub-pixel are a softmax
  over discrete intensities.
- **Row LSTM and Diagonal BiLSTM** (PixelRNN): two-dimensional LSTMs that cover the full context,
  best likelihoods at the time but slow.
- **Gated PixelCNN**: gated activations `tanh(W_f * x) ⊙ σ(W_g * x)`, and a vertical plus a
  horizontal stack that removes the blind spot of masked convolutions; conditioning on class labels
  or embeddings through biases of the gates.
- **PixelCNN++**: a discretized mixture of logistics per pixel (10 components) instead of a
  256-way softmax, conditioning on whole pixels (channel dependencies through linear mean
  coefficients), strided downsampling with U-Net-like shortcut connections instead of dilation,
  shifted convolutions instead of masks, and dropout on the residual path.

## Architecture

Reference variant: PixelCNN++ for CIFAR-10 as in the official code (`nr_resnet = 5`,
`nr_filters = 160`, `nr_logistic_mix = 10`, concat-ELU). The image in `[−1, 1]` gets a channel of
ones (to tell image from zero padding). Two streams run side by side: `u` sees the rows above
(down-shifted 2x3 convolutions) and `ul` sees the rows above and the pixels to the left (down-right
shifted 2x2 convolutions, initialized from a 1x3 down-shifted and a 2x1 right-shifted
convolution). Every gated residual layer applies concat-ELU, a shifted convolution, adds a
network-in-network projection of its skip input (the `u` stream for `ul`), concat-ELU, a
convolution to `2F` channels and the gate `a · σ(b)`. The up pass has three stages at 32², 16²
and 8² with five gated resnets each and stride-2 shifted convolutions between them; every
intermediate output is stored. The down pass mirrors it with stride-2 shifted transposed
convolutions and six gated resnets per stage at 16² and 32² (five at 8²), each taking the stored
up-pass output of the same position (in reverse order) as an extra input. A final ELU and
network-in-network layer produce 100 channels per pixel: 10 mixture logits and, per color, 10
means, 10 log-scales and 10 coefficients of the linear dependence on the previous colors. All
layers use weight normalization.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Image in `[−1, 1]`, plus a channel of ones | `[N, 4, 32, 32]` |
| Streams | `u`: down-shifted conv 2x3; `ul`: down-shifted 1x3 + right-shifted 2x1 | 2x `[N, 160, 32, 32]` |
| Up 32² | 5 gated resnets per stream (`ul` conditioned on `u`) | 2x `[N, 160, 32, 32]` |
| Up 16², 8² | Stride-2 shifted conv, 5 gated resnets | 2x `[N, 160, 8, 8]` |
| Down 8² | 5 gated resnets with the stored up-pass outputs as skip inputs | 2x `[N, 160, 8, 8]` |
| Down 16², 32² | Stride-2 shifted transposed conv, 6 gated resnets with skips | 2x `[N, 160, 32, 32]` |
| Output | ELU, network in network | `[N, 100, 32, 32]` |

## Features

- Exact log-likelihood of an image in one pass; the discretized logistic mixture puts mass on
  the edge values 0 and 255 directly.
- Sampling is sequential: one network pass per pixel (1024 for CIFAR-10), the colors of a pixel
  from its mixture in one step.
- Class-conditional variant (a projected one-hot label adds a bias to every gated resnet); image
  completion by sampling the missing pixels.
- Released TensorFlow checkpoint of the 2.92 bits/dim CIFAR-10 model (PixelCNN++).

## Compute and data

- **Training data:** CIFAR-10 (50,000 training images, 32x32); ImageNet 32x32 and 64x64
  (PixelRNN, Gated PixelCNN); Small ImageNet supported by the PixelCNN++ code.
- **Training cost:** PixelCNN++ on 8 Maxwell TITAN X GPUs reaches 3.0 bits/dim in about 10 hours
  and converges to 2.92 in about 5 days (official README); dropout 0.5, Adam with learning rate
  1e-3 and Polyak averaging in the code.
- **Results:** CIFAR-10 test bits/dim: PixelCNN 3.14, Gated PixelCNN 3.03, PixelRNN (Diagonal
  BiLSTM) 3.00, PixelCNN++ 2.92. ImageNet 32x32 / 64x64: PixelRNN 3.86 / 3.63, Gated PixelCNN
  3.83 / 3.57.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| PixelRNN (Row LSTM, Diagonal BiLSTM) | 2016 | Two-dimensional LSTM layers over the image, masked input-to-state convolutions | — |
| PixelCNN | 2016 | Masked convolutions (type A, B), 256-way softmax per sub-pixel, channels R → G → B | — |
| Gated PixelCNN / Conditional PixelCNN | 2016 | Gated activations, vertical and horizontal stacks without blind spot, class or embedding conditioning | — |
| PixelCNN++ | 2017 | Discretized logistic mixture, whole-pixel conditioning, downsampling with shortcuts, dropout | — |
| PixelSNAIL | 2017 | Causal convolutions interleaved with self-attention | — |
| PixelCNN prior of VQ-VAE | 2017 | Gated PixelCNN over discrete latent codes | [VQ-VAE](vq-vae.md) |

## Lineage

- **Predecessors:** NADE and MADE (autoregressive density estimators with masks), RIDE, spatial
  LSTMs, [LSTM](lstm.md), [ResNet](resnet.md) (residual blocks), [U-Net](u-net.md) (shortcut
  structure of PixelCNN++).
- **Successors:** [WaveNet](wavenet.md) (causal dilated convolutions on audio), PixelSNAIL, Image
  Transformer, [VQ-VAE](vq-vae.md) priors, Video Pixel Networks; autoregressive image
  transformers over discrete tokens ([VQGAN](vqgan.md), [DALL-E](dall-e.md)).

## Strengths and weaknesses

### Strengths

- Exact, tractable likelihood; stable maximum-likelihood training without adversarial games.
- Fully convolutional and parallel at training time; simple to condition.
- Better likelihoods than flows and VAEs of its time ([RealNVP](real-nvp.md) 3.49 bits/dim on
  CIFAR-10).

### Weaknesses

- Sequential sampling: one forward pass per pixel, far slower than GANs or flows.
- Samples lack global coherence despite good likelihoods; likelihood correlates poorly with
  perceptual quality.
- Fixed raster order and limited receptive field; superseded by transformers over discrete latents
  and by diffusion models.

## SiNND

```sinnd
import std.nn

layer WeightNormConv(x: [N, C, H, W]; out: int, kernel: (int, int), stride: int = 1,
                     pads: (int, int, int, int) = (0, 0, 0, 0)) -> (y: [N, out, Ho, Wo]) {
    """
    Convolution with weight normalization: kernel g · v / ‖v‖ per output channel, plus bias;
    `pads` are (top, left, bottom, right) zeros added before the convolution.
    """
    let Ho = (H + pads[0] + pads[2] - kernel[0]) ÷ stride + 1
    let Wo = (W + pads[1] + pads[3] - kernel[1]) ÷ stride + 1
    param direction: [out, C, kernel[0], kernel[1]]
    param gain: [out]
    param bias: [out]
    norm = sqrt(Sum(direction .* direction, axes=(1, 2, 3)))
    weight = direction .* Reshape(gain ./ norm, [out, 1, 1, 1])
    y = Convolve(x, weight, bias; stride, pad=pads)
}

layer WeightNormDeconv(x: [N, C, H, W]; out: int, kernel: (int, int), crop_left: int = 0)
    -> (y: [N, out, 2H, 2W]) {
    """
    Transposed convolution with stride 2 and weight normalization (norm per output channel), plus
    bias; `crop_left` columns are removed at the left so that the output is 2H x 2W.
    """
    param direction: [C, out, kernel[0], kernel[1]]
    param gain: [out]
    param bias: [out]
    norm = sqrt(Sum(direction .* direction, axes=(0, 2, 3)))
    weight = direction .* Reshape(gain ./ norm, [1, out, 1, 1])
    let crop_right = kernel[1] - 2 - crop_left
    y = ConvolveTranspose(x, weight, bias, stride=2, pad=(0, crop_left, 0, crop_right))
}

layer NetworkInNetwork(x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """Weight-normalized dense layer applied at every pixel (`nin`): a 1x1 convolution."""
    param direction: [C, out]
    param gain: [out]
    param bias: [out]
    scaled = direction .* (gain ./ sqrt(Sum(direction .* direction, axes=(0,))))
    y = Convolve(x, Reshape(Transpose(scaled), [out, C, 1, 1]), bias)
}

layer ConcatELU(x: [N, C, H, W]) -> (y: [N, 2C, H, W]) {
    """Concatenated ELU: ELU of x and -x stacked along the channels."""
    y = ELU(Concat(x, -x, axis=1))
}

layer DownShift(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Shifts the feature map down by one row (zeros enter at the top)."""
    y = Pad(x, pads=(0, 0, 1, 0, 0, 0, 0, 0))[:, :, 0:H, :]
}

layer RightShift(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Shifts the feature map right by one column (zeros enter at the left)."""
    y = Pad(x, pads=(0, 0, 0, 1, 0, 0, 0, 0))[:, :, :, 0:W]
}

layer ShiftedConv(x: [N, C, H, W]; out: int, kernel: (int, int), right: bool = false,
                  stride: int = 1) -> (y: [N, out, Ho, Wo]) {
    """
    Causal convolution without masks: down-shifted (zero padding above and on both sides, the
    kernel sees the rows above) or down-right-shifted (padding above and on the left, the kernel
    sees the pixels above and to the left).
    """
    let Ho = (H - 1) ÷ stride + 1
    let Wo = (W - 1) ÷ stride + 1
    let side = (kernel[1] - 1) ÷ 2
    if right {
        y = WeightNormConv(x; out, kernel, stride, pads=(kernel[0] - 1, kernel[1] - 1, 0, 0))
    } else {
        y = WeightNormConv(x; out, kernel, stride, pads=(kernel[0] - 1, side, 0, side))
    }
}

layer GatedResnet(x: [N, F, H, W], skip = nothing; right: bool = false) -> (y: [N, F, H, W]) {
    """
    Gated residual block: concat-ELU, shifted convolution (2x3 down or 2x2 down-right), plus a
    network-in-network projection of the skip input (the vertical stream or the stored up-pass
    features), concat-ELU, convolution to 2F channels and a sigmoid gate: x + a · σ(b).
    """
    let kernel = ifelse(right, (2, 2), (2, 3))
    h = ShiftedConv(ConcatELU(x); out=F, kernel, right)
    if !isnothing(skip) {
        h = h + NetworkInNetwork(ConcatELU(skip), out=F)
    }
    gated = ShiftedConv(ConcatELU(h); out=2 * F, kernel, right)
    y = x + gated[:, 0:F, :, :] .* sigmoid(gated[:, F:2 * F, :, :])
}

model PixelCNNpp(x: [N, 3, 32, 32]; filters: int = 160, resnets: int = 5, mixtures: int = 10)
    -> (logits: [N, 10 * mixtures, 32, 32]) {
    """
    PixelCNN++ for CIFAR-10 (images in [-1, 1]): a vertical stream u (pixels above) and a
    horizontal stream ul (pixels above and to the left) of shifted convolutions; an up pass of
    three stages (32², 16², 8²) with five gated resnets each and strided downsampling, a down pass
    with transposed-convolution upsampling whose gated resnets take the stored up-pass features as
    skip inputs (U-Net-like). Output: per pixel the parameters of a mixture of `mixtures`
    discretized logistics, channels (mixture logits, then per color means, log-scales and
    coefficients of the RGB dependencies).
    """
    padded = Concat(x, ones_like(x[:, 0:1, :, :]), axis=1)
    u = DownShift(ShiftedConv(padded, out=filters, kernel=(2, 3)))
    ul = DownShift(ShiftedConv(padded, out=filters, kernel=(1, 3))) +
        RightShift(ShiftedConv(padded, out=filters, kernel=(2, 1), right=true))
    u_in = u
    ul_in = ul
    (u32, ul32) = for i in 0:resnets {
        u = GatedResnet(u)
        ul = GatedResnet(ul, u, right=true)
        yield (u, ul)
    }
    u = ShiftedConv(u, out=filters, kernel=(2, 3), stride=2)
    ul = ShiftedConv(ul, out=filters, kernel=(2, 2), right=true, stride=2)
    u_down16 = u
    ul_down16 = ul
    (u16, ul16) = for i in 0:resnets {
        u = GatedResnet(u)
        ul = GatedResnet(ul, u, right=true)
        yield (u, ul)
    }
    u = ShiftedConv(u, out=filters, kernel=(2, 3), stride=2)
    ul = ShiftedConv(ul, out=filters, kernel=(2, 2), right=true, stride=2)
    u_down8 = u
    ul_down8 = ul
    (u8, ul8) = for i in 0:resnets {
        u = GatedResnet(u)
        ul = GatedResnet(ul, u, right=true)
        yield (u, ul)
    }
    # down pass: the up-pass features in reverse order as skip inputs
    for i in 0:resnets {
        let k = resnets - 2 - i
        if k >= 0 {
            u = GatedResnet(u, u8[k])
            ul = GatedResnet(ul, Concat(u, ul8[k], axis=1), right=true)
        } else {
            u = GatedResnet(u, u_down8)
            ul = GatedResnet(ul, Concat(u, ul_down8, axis=1), right=true)
        }
    }
    u = WeightNormDeconv(u, out=filters, kernel=(2, 3), crop_left=1)
    ul = WeightNormDeconv(ul, out=filters, kernel=(2, 2))
    for i in 0:resnets + 1 {
        let k = resnets - 1 - i
        if k >= 0 {
            u = GatedResnet(u, u16[k])
            ul = GatedResnet(ul, Concat(u, ul16[k], axis=1), right=true)
        } else {
            u = GatedResnet(u, u_down16)
            ul = GatedResnet(ul, Concat(u, ul_down16, axis=1), right=true)
        }
    }
    u = WeightNormDeconv(u, out=filters, kernel=(2, 3), crop_left=1)
    ul = WeightNormDeconv(ul, out=filters, kernel=(2, 2))
    for i in 0:resnets + 1 {
        let k = resnets - 1 - i
        if k >= 0 {
            u = GatedResnet(u, u32[k])
            ul = GatedResnet(ul, Concat(u, ul32[k], axis=1), right=true)
        } else {
            u = GatedResnet(u, u_in)
            ul = GatedResnet(ul, Concat(u, ul_in, axis=1), right=true)
        }
    }
    logits = NetworkInNetwork(ELU(ul), out=10 * mixtures)
}
```

- **Fidelity:** faithful: PixelCNN++ CIFAR-10 model of the official code (`train.py` defaults:
  5 resnets per stage, 160 filters, 10 mixtures, concat-ELU), test time (dropout off), 53,659,080
  parameters (77,244,104 with `-D filters=192`, the 192 feature maps the paper reports). Weight
  normalization is written out (`g · v / ‖v‖`), the shifted convolutions as zero padding plus
  `Convolve`, the shifted transposed convolutions as `ConvolveTranspose` with a column crop. With
  random weights the export matches an own TensorFlow transcription of `model.py` and `nn.py`
  within 4.2e-7, and changing one input pixel leaves the outputs of that pixel and all earlier
  pixels unchanged (causality). The block outputs the mixture parameters; the discretized logistic
  likelihood (loss) and the sequential sampling loop (one pass per pixel, colors sampled from the
  selected logistic) are left out, as are class conditioning and data-dependent initialization.
  Compute counts the convolutions of the export at batch 1.
- **Std ops:** `Convolve`, `ConvolveTranspose`, `ELU`, `Concat`, `Pad`, `Reshape`, `Transpose`,
  `Sum`, `sqrt`, `sigmoid`, `ones_like`.
- **Local layers:** `WeightNormConv`, `WeightNormDeconv`, `NetworkInNetwork`, `ConcatELU`,
  `DownShift`, `RightShift`, `ShiftedConv`, `GatedResnet`.
- **ONNX:** exports with `sinnd-onnx`.

## References

- **Paper:** Aäron van den Oord, Nal Kalchbrenner, Koray Kavukcuoglu, "Pixel recurrent neural
  networks", ICML 2016, <https://arxiv.org/abs/1601.06759>
- **Code:** PixelCNN++ (official, TensorFlow) <https://github.com/openai/pixel-cnn>
- **Reference implementation:** `model_spec` in
  <https://github.com/openai/pixel-cnn/blob/master/pixel_cnn_pp/model.py> and the layers in
  `pixel_cnn_pp/nn.py`
- **Further reading:** Aäron van den Oord, Nal Kalchbrenner, Oriol Vinyals, Lasse Espeholt, Alex
  Graves, Koray Kavukcuoglu, "Conditional image generation with PixelCNN decoders", 2016,
  <https://arxiv.org/abs/1606.05328>; Tim Salimans, Andrej Karpathy, Xi Chen, Diederik P. Kingma,
  "PixelCNN++: improving the PixelCNN with discretized logistic mixture likelihood and other
  modifications", ICLR 2017, <https://arxiv.org/abs/1701.05517>
