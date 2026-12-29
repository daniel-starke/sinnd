---
name: Attention Free Transformer
aliases: [AFT, AFT-full, AFT-local, AFT-conv, AFT-simple]
authors: [Shuangfei Zhai, Walter Talbott, Nitish Srivastava, Chen Huang, Hanlin Goh, et al.]
organization: [Apple]
published: 2021-05-28
field: language
fields: [sequence, vision/classification]
tags: [transformer, attention-free, efficient-attention, token-mixing, locality, position-bias, image-classification, language-model]
parameters:
  AFT-full tiny: 6.3M
  AFT-full small: 22.6M
  AFT-conv tiny: 5.9M
  AFT-conv small: 23.0M
sinnd: faithful
---

# Attention Free Transformer

The Attention Free Transformer replaces the query-key dot product with an elementwise context
reduction: the values are averaged with weights `exp(K + w)`, where `w` is a learned pairwise
position bias, and the result is gated by `sigmoid(Q)`. This keeps interactions between all
positions but needs `O(T d)` memory instead of an `n × n` attention matrix, and it comes close to
the Transformer on autoregressive image and character modelling and on ImageNet classification.

## Purpose and applications

Dot-product attention costs `O(T² d)` time and `O(T²)` memory in the sequence length, which is what
the efficient-Transformer line attacks by sparsifying, hashing, compressing or linearizing the
attention matrix. AFT removes the dot product instead: key and value are combined elementwise with a
learned position bias, and only then is the query multiplied in, also elementwise. The paper points
out that this is equivalent to attention with as many heads as feature dimensions, whose attention
matrices share one factorized form (Eq. 3); the resulting map is non-negative and normalized like
softmax attention, so it can be dropped into a Transformer block unchanged. The operation is
therefore used where attention dominates the cost: high-resolution autoregressive image models
(CIFAR-10 as a sequence of 3,072 values), character-level language models (enwik8), and vision
transformers whose token count grows with the image size. The variants AFT-local and AFT-conv add
locality as a bias rather than a hard constraint, so every position still sees the whole context;
AFT-conv is fully convolutional and accepts inputs larger than it was trained on.

## Key innovations

- **Attention without products**: each output position `t` reduces the whole context with weights
  `exp(K_t' + w_t,t')`, normalized over `t'`, and multiplies the result elementwise with
  `sigmoid(Q_t)` (Eq. 2). No `Q Kᵀ` is formed, so memory is `O(Td)` in both the length and the
  width, and the cost is `O(T²d)` time — the same time as attention, a factor `T` less memory.
- **Implicit full-rank attention**: rewriting Eq. 2 as `Y_t^i = <a_t^i, V^i>` with weights
  `a_t^i = sigmoid(Q_t^i) exp(K^i + w_t)/Σ exp(K^i + w_t)` (Eq. 3) shows one attention vector per
  feature channel, i.e. as many heads as dimensions, all sharing the position bias. Keys are shared
  across those "heads" and only gate the values.
- **Factorized position bias**: `w_t,t' = u_t · v_t'` with a small `d'` (128 or 256) instead of a
  free `T × T` table (Eq. 7). This cuts the parameters per layer from 9.6M to 0.6M and improves
  accuracy (Table 3: 2.74 against 2.84 bits/dim on CIFAR-10).
- **Locality as a bias, weight sharing as a convolution**: AFT-local zeroes `w` outside
  `|t − t'| < s` (Eq. 4), which saves time but keeps global connectivity, since a place with the
  bias 0 still counts with the weight of its key; AFT-conv makes `w` depend only on the relative
  offset and implements Eq. 2 as a depth-wise 1D convolution of `exp(K) ⊙ V` with `exp(w) − 1` plus
  a global sum (Eq. 6), with one bias set per head and a gain/bias reparameterization. That is a CNN
  with a global receptive field, so it is fully convolutional and handles variable input sizes.

## Architecture

The reference variant of the classification experiment is AFT-full tiny, the DeiT tiny vision
transformer with the self-attention sublayer replaced; the language and image-modelling experiments
use the AFT-local decoder of the same block.

| Stage | Operation | Output shape |
|---|---|---|
| Input | image 224 × 224, RGB | `[N, 3, 224, 224]` |
| Patch embedding | 16 × 16 convolution, stride 16, then [class] token and learned position embeddings | `[N, 197, 192]` |
| 12 blocks | pre-norm: layer norm, AFT layer with residual, layer norm, 768-wide GELU MLP with residual | `[N, 197, 192]` |
| Head | layer norm on the class token, linear 192 → 1,000 | `[N, 1000]` |

The AFT layer projects `X` to `Q`, `K` and `V` of the full width (one head, `d_k = d_v = d = 192`),
builds `exp(w)` from two `[T, 128]` factors, and computes
`Linear(sigmoid(Q) ⊙ (exp(w) (exp(K) ⊙ V)) / (exp(w) exp(K)))`; the final `Linear` is the output
projection of the attention it replaces, which the paper does not mention but its parameter counts
include. The autoregressive variants restrict the sum to `t' ≤ t`.

## Features

- A drop-in replacement for multi-head attention in an otherwise unchanged Transformer block: same
  `Q`, `K`, `V` projections, the same output projection and no change to the MLP.
- Memory linear in both the context length and the width; at `T = 197` the gain over a Transformer
  is small (1.8 against 1.9 GB in inference), at `T = 1,024` it is 11.3 against 29.4 GB in training.
- Encoder and causal decoder modes; AFT-local and AFT-conv keep global connectivity, unlike sparse
  or windowed attention, AFT-conv is fully convolutional and works at resolutions it was not trained
  on (trained with crops of 224, evaluated with 384: 81.6 against 81.0).
- Supports sparsification of the position bias (entropy regularization, Gumbel-softmax sampling down
  to one offset per head), quantization and pruning of `w`.
- No official implementation or checkpoint is known.

## Compute and data

- **Training data:** CIFAR-10 (3,072-step autoregressive sequences), enwik8 (100M characters of
  Wikipedia) and ImageNet-1K (DeiT recipe, no extra data).
- **Training cost:** 8 × V100; CIFAR-10 takes 200 epochs, enwik8 100 epochs with batches of 128 and
  weight decay 0.5. AFT-local-32 with 24 layers of width 256 runs 2.04 iterations per second against
  1.42 of the Transformer with 12 layers of width 512 (44% faster), with 11.2 against 29.4 GB.
- **Results:** CIFAR-10 autoregressive modelling 2.74 bits/dim (AFT-local-256, 24 × 256) against
  2.86 for a 24 × 256 Transformer and 2.92 for PixelCNN++; enwik8 1.154 bits per character
  (AFT-local-32, 24 × 256) against 1.130 for a Transformer of that shape, 1.137 for one of 12 × 512
  and 1.195 / 1.298 / 1.207 / 1.199 for Reformer, Synthesizer, Linear Transformer and Performer;
  ImageNet-1K 72.4 / 79.8 top-1 for AFT-full tiny / small (DeiT: 72.2 / 79.9) and 74.8 / 81.0 for
  AFT-conv tiny / small, 83.4 for AFT-conv fine-tuned from DeiT base with crops of 384 (DeiT base
  82.9).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| AFT-local | 2021 | position bias only inside a window `\|t − t'\| < s`, global connectivity kept; best at s = 32 for enwik8, 256 for CIFAR-10 | — |
| AFT-simple | 2021 | no position bias, the reduction becomes `Σ softmax(K) ⊙ V`; 2.89 bits/dim, 1.209 bpc | — |
| AFT-conv | 2021 | relative offsets with weight sharing per head, depth-wise convolution plus a global sum; fully convolutional, 80.8 top-1 with 384 heads and kernel 11, 81.0 with kernel 15 | — |
| Sparse position bias | 2021 | entropy regularization of `softmax(w)`, or Gumbel-softmax down to one offset per head: 80.9 / 79.9 top-1 | — |
| LambdaNetworks | 2021 | position-dependent content and position embeddings with a linear attention reduction; 80.0 top-1 for the small model | — |
| Linear Transformer | 2020 | kernel feature maps factorize the softmax kernel instead of replacing the dot product; `O(T d²)` time, `O(d²)` state | [Linear Transformer](linear-transformer.md) |
| FNet | 2021 | fixed Fourier mixing in place of any learned token interaction | [FNet](fnet.md) |
| MLP-Mixer | 2021 | learned MLP over the token axis instead of a position-indexed reduction | [MLP-Mixer](mlp-mixer.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the block that is kept unchanged) and the
  linearized-attention line ([Linear Transformer](linear-transformer.md), Performer), which reorders
  `Q`, `K`, `V` but keeps a dot product; [Vision Transformer](vision-transformer.md) and DeiT (the
  classification geometry and training recipe).
- **Successors:** [RWKV](rwkv.md), which makes the position bias a decay per channel, so that the
  average becomes a recurrence.

## Strengths and weaknesses

### Strengths

- Memory linear in both the length and the width, with a non-negative, normalized weighting like
  attention, so quality stays close to the Transformer it replaces (72.4 against 72.2 top-1 for the
  tiny ViT).
- The whole layer is elementwise products and a matrix product with a `T × T` bias; it needs no
  custom kernel, no sampling and no hashing, and the bias can be sparsified for deployment.
- AFT-conv is a genuine CNN with global receptive field: it shares weights over the sequence and
  keeps its accuracy at input sizes it was not trained on.
- Locality is a soft bias, so AFT-local keeps every position reachable and beats hard local
  attention without losing the global term.

### Weaknesses

- Time stays `O(T² d)` (or `O(T s d)` locally) and the full `exp(w)` matrix is materialized, so the
  speed gain over attention is modest; the win is memory, which shows at 1,024 tokens and beyond.
- The result depends on how `w` is parameterized: without the factors AFT-full loses 1.6 points on
  ImageNet, AFT-conv without the gain and offset per head 1.4 points, and AFT-conv without the query
  1.5 points.
- AFT-conv ties the key width to the number of heads and convolves over the sequence axis, so it
  assumes a spatial or temporal layout; it is not a general drop-in for arbitrary token sets.
- On enwik8 it does not reach the test loss of the Transformer, and on ImageNet AFT-full only
  matches DeiT; AFT-conv is better.
- AFT-full and AFT-local are bound to the lengths they were trained on.

## SiNND

```sinnd
import std.nn

layer PositionBias(; length: int, rank: int) -> (w: [length, length]) {
    """
    Learned bias of every pair of a target place (rows) and a source place (columns), the product
    of two narrow matrices (paper Eq. 7).
    """
    param u: [length, rank]
    param v: [length, rank]
    w = u * v'
}

layer AttentionFree(x: [N, T, D], weights: [T, T]) -> (y: [N, T, D]) {
    """
    AFT-full and AFT-local (paper Eq. 2): every channel of the output is a mean of the values with
    the weights `exp(key + bias)`, multiplied by a gate from the query. `weights` is `exp(bias)`,
    so the sums are two matrix products and no array of size `T x T x D` is needed.
    """
    q = Linear(x, out=D)
    k = exp(Linear(x, out=D))
    v = Linear(x, out=D)
    y = Linear(Sigmoid(q) .* (weights * (k .* v)) ./ (weights * k), out=D)
}

layer ConvAttentionFree(x: [N, H, W, D]; heads: int, kernel: int) -> (y: [N, H, W, D]) {
    """
    AFT-conv (paper Eq. 6 and 8): the bias depends on the offset only and is 0 outside a window of
    `kernel x kernel` places. The weights `exp(bias) - 1` are then a depthwise convolution, and the
    1 is a sum over the whole image. The key has one channel per head, which all `D / heads`
    channels of the values of that head share.
    """
    param bias: [heads, kernel, kernel]
    param gain: [heads, 1, 1]
    param shift: [heads, 1, 1]
    let C = D / heads
    centered = bias .- Mean(bias, axes=(1, 2), keepdims=true)
    deviation = sqrt(Mean(centered .* centered, axes=(1, 2), keepdims=true))
    window = exp(gain .* centered ./ deviation .+ shift) - 1.0
    window = Unsqueeze(window, axis=1)                         # [heads, 1, kernel, kernel]
    q = Linear(x, out=D)
    k = exp(Rearrange(Linear(x, out=heads), [N, H, W, heads], [N, heads, H, W]))
    v = Rearrange(Linear(x, out=D), [N, H, W, (heads, C)], [(N, C), heads, H, W])
    kv = Rearrange(v, [(N, C), heads, H, W], [N, C, heads, H, W]) .* Unsqueeze(k, axis=1)
    kv = Rearrange(kv, [N, C, heads, H, W], [(N, C), heads, H, W])
    let pad = kernel ÷ 2
    top = Convolve(kv, window; pad, groups=heads) .+ Sum(kv, axes=(2, 3), keepdims=true)
    bottom = Convolve(k, window; pad, groups=heads) .+ Sum(k, axes=(2, 3), keepdims=true)
    top = Rearrange(top, [(N, C), heads, H, W], [N, H, W, heads, C])
    bottom = Rearrange(bottom, [N, heads, H, W], [N, H, W, heads, 1])
    y = Linear(Sigmoid(q) .* Rearrange(top ./ bottom, [N, H, W, heads, C], [N, H, W, (heads, C)]),
               out=D)
}

model AttentionFreeTransformer(img: [N, 3, height, width]; height: int = 224, width: int = 224,
                               classes: int = 1000, patch: int = 16, dim: int = 192,
                               layers: int = 12, rank: int = 128) -> (logits: [N, classes]) {
    """
    AFT-full tiny (paper Table 7): the vision transformer DeiT tiny with AFT-full in place of
    attention. The biases fix the size of the image.
    """
    let T = (height ÷ patch) * (width ÷ patch) + 1
    param class_token: [1, 1, dim]
    param positions: [1, T, dim]
    x = Concat(Expand(class_token, [N, 1, dim]), PatchEmbed(img; dim, patch), axis=1) .+ positions
    for i in 0:layers {
        weights = exp(PositionBias(; length=T, rank)())
        x = x + AttentionFree(LayerNorm(x, eps=1e-6), weights)
        x = x + MLP(LayerNorm(x, eps=1e-6))
    }
    logits = Linear(LayerNorm(x[:, 0], eps=1e-6), out=classes)
}

model AFTConv(img: [N, 3, height, width]; classes: int = 1000, patch: int = 16, dim: int = 384,
              layers: int = 12, heads: int = 384, kernel: int = 15) -> (logits: [N, classes]) {
    """
    AFT-conv small with 384 heads and windows of 15 x 15 places (paper Table 7). It has neither a
    class token nor vectors for the places, so it takes images of any size; the head reads the
    mean over the image.
    """
    x = Rearrange(Conv(img; out=dim, kernel=patch, stride=patch), [N, dim, H, W], [N, H, W, dim])
    for i in 0:layers {
        x = x + ConvAttentionFree(LayerNorm(x, eps=1e-6); heads, kernel)
        x = x + MLP(LayerNorm(x, eps=1e-6))
    }
    logits = Linear(Mean(LayerNorm(x, eps=1e-6), axes=(1, 2)), out=classes)
}

model AFTLocal(@dtype(:int64) ids: [N, T]; vocab: int = 256, dim: int = 256, layers: int = 24,
               window: int = 256, rank: int = 64, max_length: int = 3072)
    -> (logits: [N, T, vocab]) {
    """
    AFT-local-256 for images as sequences of color values (paper §5.1): `logits[:, t]` scores the
    value after `ids[:, t]`. Every place sees itself and all earlier ones; places closer than
    `window` have a learned bias, the others the bias 0.
    """
    param values: [vocab, dim]
    """Vector of every value, the same for red, green and blue."""
    param positions: [max_length, dim]
    x = Gather(values, ids) .+ positions[0:T]
    distance = Unsqueeze(arange(T), axis=1) .- arange(T)
    for i in 0:layers {
        bias = PositionBias(; length=max_length, rank)()[0:T, 0:T]
        weights = Where(distance .< 0, 0.0, Where(distance .< window, exp(bias), 1.0))
        x = x + AttentionFree(LayerNorm(x, eps=1e-6), weights)
        x = x + MLP(LayerNorm(x, eps=1e-6))
    }
    logits = Linear(LayerNorm(x, eps=1e-6), out=vocab)
}
```

- **Fidelity:** faithful to three models of the paper: AFT-full tiny and AFT-conv small for images
  and AFT-local-256 for images as sequences of 3,072 color values. The places of the first and last
  one are bound to the trained length, `AFTConv` takes images of any size. Left out: dropout and the
  other training parts, and the drawing of images from `AFTLocal`.
- **Not in the paper:** the output layer of the AFT layer, the biases of the linear layers and the
  norm before the head follow the DeiT blocks that the paper starts from; the parameter counts fit
  only with them. Which standard deviation Equation 8 means is open, here it divides by the number
  of values. `AFTLocal` uses the same blocks, and its head is not tied.
- **Checked:** there are no released weights. With random weights at small sizes all three models
  differ by at most 1.2e-6 (range -4 to 4) from Equation 2 computed place by place, `AFTConv` with
  images of two sizes and with one and several channels per head.
- **Parameters:** 6,322,600 for AFT-full tiny (paper 6.3M) and 23,020,648 for AFT-conv small with
  384 heads and kernel 15 (23.0M); with kernel 11 it has 22,541,416 (22.5M) and with 16 heads
  20,298,088 (20.3M). `AFTLocal` has 29,309,696, the paper gives no number.
- **Std ops:** `Linear`, `exp`, `Sigmoid`, `Mean`, `sqrt`, `Unsqueeze`, `Rearrange`, `Convolve`,
  `Sum`, `Concat`, `Expand`, `PatchEmbed`, `LayerNorm`, `MLP`, `Conv`, `Gather`, `arange`, `Where`.
- **Local layers:** `PositionBias`, `AttentionFree` (AFT-full and AFT-local) and `ConvAttentionFree`
  (AFT-conv).
- **ONNX:** all three models export with `sinnd-onnx`: `AttentionFreeTransformer` has 343 nodes,
  `AFTConv` 648 and `AFTLocal` 792.

## References

- **Paper:** Shuangfei Zhai, Walter Talbott, Nitish Srivastava, Chen Huang, Hanlin Goh, Ruixiang
  Zhang, Josh Susskind, "An Attention Free Transformer", 2021. <https://arxiv.org/abs/2105.14103>
- **Code:** none by the authors
- **Reference implementation:** <https://github.com/rish-16/aft-pytorch>, unofficial layers for
  AFT-full, AFT-simple and AFT-local with an unfactorized bias
- **Further reading:** Yi Tay et al., "Synthesizer: Rethinking Self-Attention in Transformer
  Models", 2020 <https://arxiv.org/abs/2005.00743>; Irwan Bello, "LambdaNetworks: Modeling
  Long-Range Interactions Without Attention", ICLR 2021 <https://arxiv.org/abs/2102.08602>
