---
name: Linear Transformer
aliases: [Performer, FAVOR+]
authors: [Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret]
organization: [Idiap Research Institute, EPFL, Google Research, DeepMind]
published: 2020-06-29
venue: ICML 2020
field: language
fields: [sequence, generative/image]
tags: [transformer, self-attention, linear-attention, efficient-attention, kernel, random-features, performer, long-context, autoregressive, language-model]
parameters:
  Linear Transformer (MNIST): 6.4M
  Performer (TrEMBL): 76M
license: MIT (Linear Transformer code), Apache-2.0 (Performer code)
sinnd: faithful
---

# Linear Transformer

Linear attention replaces the `softmax(QKᵀ)` matrix with a dot product of feature maps,
`φ(Q) φ(K)ᵀ`, and uses the associative law to contract `φ(K)ᵀV` once instead of for every query.
Attention becomes linear in the sequence length, causal masking becomes a prefix sum, and the layer
can be read as a recurrent network that keeps `φ(K)ᵀV` as its state. Performer (FAVOR+) extends the
same mechanism to an unbiased estimate of the *softmax* kernel with positive orthogonal random
features.

## Purpose and applications

Self-attention compares every token with every other one, so its time and memory grow with the
square of the context. Reformer and Sparse Transformer cut the exponent with hashing and fixed
sparse patterns, but neither speeds up autoregressive inference: a decoder still attends over all
previous tokens. Linear Transformer (§1, §3) changes the attention function itself so that the cost
is `O(N · C · M)` for a `C`-dimensional feature map, and so that a causal layer holds a
constant-size state between steps. The paper's title is the finding: a causally masked transformer
*is* a recurrent network (Eqs (16)-(20)), which allows image generation pixel by pixel more than
4,000 times faster on CIFAR-10 and training on sequences of 65,536 elements. Performer (Choromanski
et al.) makes the same `O(N)` mechanism approximate softmax rather than a hand-picked kernel, which
is what let the family train without changing the model's behavior. The feature-map view underlies
most later efficient attention (Linformer, Random Feature Attention, cosFormer, gated linear
attention, RetNet).

## Key innovations

- **Kernelized attention**: any non-negative similarity defines attention as
  `V'_i = Σ_j sim(Q_i,K_j) V_j / Σ_j sim(Q_i,K_j)` (Eq. (3)). With `sim(q,k) = φ(q)ᵀφ(k)` the sums
  factor, and `(φ(Q)φ(K)ᵀ)V = φ(Q)(φ(K)ᵀV)` (Eq. (6)) turns the `N × N` matrix into a `C × M`
  summary that every query reuses (§3.2).
- **Causal prefix sums**: causal masking keeps the factorization. `S_i = Σ_{j≤i} φ(K_j)V_jᵀ` and
  `Z_i = Σ_{j≤i} φ(K_j)` are cumulative sums (Eqs (10)-(12)), so the parallel training pass is one
  `CumSum` and the sequential pass is a recurrence with `O(C · M)` state (Eqs (16)-(20)).
- **Trained with a positive feature map**: `φ(x) = elu(x) + 1` (Eq. (7)) keeps the scores positive
  and the gradients alive for negative inputs, at `O(N · D · M)` cost; the paper shows it converges
  to the softmax model's loss on a copy task (Figure 2).
- **FAVOR+**: Performer's estimator of `exp(qᵀk)` is *positive* random features,
  `φ(x) = exp(ωᵀx - ‖x‖²/2)` with `ω ~ N(0, I)` and a mirrored second half (Lemma 1), whose error
  vanishes where the kernel is small, unlike trigonometric features; orthogonal (R-ORF) projections
  reduce the variance further (§2.4), and the same mechanism works for the Gaussian and other
  kernels. Unidirectional attention uses prefix sums over the feature outer products (Algorithm 1).

## Architecture

Both models are the standard Transformer block with the attention function replaced: query, key and
value projections, a multi-head output projection, a feed-forward network and layer norms. The
reference variant of the linear transformer is the autoregressive MNIST model of §4.2.1 and of the
authors' released weights: 8 post-norm layers, 8 heads of 32 dims, width 256 of which half is the
value embedding of the 256 byte values and half a fixed sinusoidal position encoding, a 1,024-wide
ReLU feed-forward network, 783 inputs and a mixture of 10 logistic distributions as output.

| Stage | Operation | Output shape |
|---|---|---|
| Input | pixel values 0-255 | `[N, 783]` |
| Embedding | 256-entry table of width 128, concatenated with 128 sinusoidal position features | `[N, 783, 256]` |
| 8 layers | causal linear attention (8 heads × 32) over the prefix sums `S_i`, `Z_i`, then the post-norm 1024-wide ReLU feed-forward network | `[N, 783, 256]` |
| Head | layer norm, one affine map to the logits, means and scales of the mixture | `[N, 783, 30]` |

The Performer is the same block with FAVOR+ attention. Its protein model (§4.4 of the Performer
paper) has `(heads, layers, d_ff, d) = (8, 36, 1024, 512)`, pre-norm layers, 1,024 residues and a
vocabulary of the 20 standard and 5 anomalous amino acids plus four special tokens.

## Features

- Linear time and memory in the sequence length for training; constant memory per decoded token, so
  one GPU can generate 10,000 MNIST images at once (§4.2.1).
- Exact attention for the chosen kernel, no sparsification or hashing; the feature map is a design
  choice, and the same code supports polynomial, RBF, ReLU and softmax kernels.
- Performer's softmax estimate is unbiased with variance falling in the region where the true
  attention weights are small, and it needs `m` projections with `m ≈ d log d` rather than `m ~ L`.
- The recurrence gives streaming inference without a KV cache of length `N`: two state matrices
  replace the whole prefix.
- The authors released the weights of the MNIST models (linear and softmax) with their demonstration
  notebook; the Performer's protein models are code only.

## Compute and data

- **Training data:** MNIST (60K images as sequences of 784 pixels), CIFAR-10 (16 layers, one week on
  one GPU), the 80-hour WSJ speech corpus (40-dimensional filterbanks, 800 frames on average), and
  for the Performer the January 2019 TrEMBL release (104.9M training sequences, cropped to 1,024
  residues; a second task concatenates them to 8,192).
- **Training cost:** the causal layer costs `O(N · C · M)` instead of `O(N² · M)`; on an 11 GB GTX
  1080 Ti softmax attention fits 4,096 elements and LSH attention 16,384, while the linear layer is
  faster and smaller than both at every length (Figure 1). All MNIST models train for 250 epochs
  with RAdam; the Performer's protein models use 16×16 TPU v2 chips.
- **Results:** MNIST autoregressive generation 0.644 bits/dim against 0.621 for softmax, at 142.8
  images/s instead of 0.45 (Table 1); CIFAR-10 3.40 bits/dim against 3.47, at 17.85 images/s instead
  of 0.004 (Table 2); WSJ phoneme error rate 8.08 against 10.94 for a Bi-LSTM and 9.33 for LSH-4, at
  824 s per epoch instead of 2,711 for the softmax transformer (Table 3). Performer: bidirectional
  TrEMBL masked prediction 36.09 % accuracy and 8.36 perplexity with the ReLU features, against
  33.32 / 9.22 for the Transformer and 33.00 / 9.24 for the softmax features (Table 2 of its
  appendix), and a 6-layer Performer matching a 12-layer Reformer on ImageNet64 at 12,288 tokens
  (Figure 7).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Performer / FAVOR+ | 2020 | positive orthogonal random features estimate the softmax kernel; unidirectional form by prefix sums | — |
| Linformer | 2020 | low-rank projection of keys and values instead of a feature map | [Linformer](linformer.md) |
| Random Feature Attention | 2021 | random Fourier features with a learned scale, softmax-like weights | — |
| cosFormer | 2022 | cosine re-weighting restores a locality bias the linear form loses | — |
| Gated linear attention | 2023 | data-dependent decay on the recurrent state, trained in parallel | [Gated Linear Attention](gated-linear-attention.md) |
| RetNet | 2023 | fixed exponential decay, three computation forms (parallel, recurrent, chunked) | [RetNet](retnet.md) |
| Mamba / selective scan | 2023 | input-dependent state transition instead of a fixed kernel feature map | [Mamba](mamba.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the block and the attention it replaces),
  [Reformer](reformer.md) and [Sparse Transformer](sparse-transformer.md) (the efficient-attention
  line the paper compares against), and the kernel view of attention of Tsai et al. (2019).
- **Successors:** Performer (this sheet), [Linformer](linformer.md),
  [Gated Linear Attention](gated-linear-attention.md), [RetNet](retnet.md), [Based](based.md),
  [MiniMax-01](minimax-01.md) and the linear-attention hybrids of 2024-2026, whose recurrent state
  is the same `φ(K)ᵀV` matrix with a decay.

## Strengths and weaknesses

### Strengths

- Exact and simple: no hashing, no sparse pattern, no approximation error for the chosen kernel, and
  the implementation is a handful of matrix products.
- The causal form is both a parallel prefix sum for training and a constant-state recurrence for
  inference, which no windowed or hashed attention gives.
- Memory does not grow with the context during generation; image and audio models decode thousands
  of steps with the same footprint.
- The mechanism is a template: swapping `φ` gives polynomial, RBF, ReLU or (with Performer) softmax
  attention without touching the rest of the model.

### Weaknesses

- A fixed feature map is a modelling choice: `elu(x) + 1` cannot represent the sharp, nearly one-hot
  attention that softmax produces, and the paper's own results trail softmax on speech (8.08 against
  5.12 PER).
- The Performer estimate is only unbiased in expectation; small `m` gives visible variance, the
  feature draw must be redrawn across steps for the best results, and ORFs need `m ≤ d` per block.
- The recurrent state is `C × M` per head, which is large for wide heads, and the prefix-sum tensor
  of the parallel form is `N · C · M` before the summation.
- Later decoders with sliding windows, RoPE scaling and grouped-query attention keep exact softmax
  attention and have largely displaced the approximation on quality-sensitive tasks.

## SiNND

```sinnd
import std.nn

layer LinearLayer(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """
    Transformer layer with causal linear attention (paper §3.3), the attention `φ(q) φ(k)` with the
    positive features `φ(x) = elu(x) + 1`. The sums over the keys are the same for all queries up
    to the position: `S_t = Σ φ(k_s) v_s'` and `Z_t = Σ φ(k_s)` for `s <= t`.
    """
    let W = D / heads
    q = ELU(Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, T, heads, W])) + 1.0
    k = ELU(Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, T, heads, W])) + 1.0
    v = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, T, heads, W])
    s = CumSum(Unsqueeze(k, axis=4) .* Unsqueeze(v, axis=3), axis=1)                 # [N, T, heads, W, W]
    z = CumSum(k, axis=1)
    a = Squeeze(Unsqueeze(q, axis=3) * s, axis=3) ./ (Sum(q .* z, axes=-1, keepdims=true) + 1e-6)
    x = LayerNorm(x + Linear(Rearrange(a, [N, T, heads, W], [N, T, (heads, W)]), out=D))
    y = LayerNorm(x + MLP(x; hidden, act=ReLU))
}

layer LinearCell(x: [N, D], s: [N, heads, D / heads, D / heads], z: [N, heads, D / heads];
                 heads: int, hidden: int)
    -> (y: [N, D], s: [N, heads, D / heads, D / heads], z: [N, heads, D / heads]) {
    """
    The same layer as a recurrent network (paper §3.4, Equations 16 to 20): the state `s`, `z` has a
    fixed size, so every step costs the same.
    """
    let W = D / heads
    q = ELU(Rearrange(Linear(x, out=D), [N, (heads, W)], [N, heads, W])) + 1.0
    k = ELU(Rearrange(Linear(x, out=D), [N, (heads, W)], [N, heads, W])) + 1.0
    v = Rearrange(Linear(x, out=D), [N, (heads, W)], [N, heads, W])
    s = s + Unsqueeze(k, axis=3) .* Unsqueeze(v, axis=2)
    z = z + k
    a = Squeeze(Unsqueeze(q, axis=2) * s, axis=2) ./ (Sum(q .* z, axes=-1, keepdims=true) + 1e-6)
    x = LayerNorm(x + Linear(Rearrange(a, [N, heads, W], [N, (heads, W)]), out=D))
    y = LayerNorm(x + MLP(x; hidden, act=ReLU))
}

model LinearTransformer(@dtype(:int64) pixels: [N, T]; dim: int = 256, layers: int = 8,
                        heads: int = 8, hidden: int = 1024, mixtures: int = 10)
    -> (mixture: [N, T, 3mixtures]) {
    """
    Image model for MNIST (paper §4.2.1): from the pixels up to `t` it predicts pixel `t + 1` as a
    mixture of logistic distributions, with the scores, the means and the scales of the mixtures.
    """
    x = Concat(Embedding(pixels; num=256, dim=dim / 2),
               Expand(SinusoidalPositions(arange(T); dim=dim / 2), [N, T, dim / 2]), axis=2)
    for i in 0:layers {
        x = LinearLayer(x; heads, hidden)
    }
    mixture = Linear(LayerNorm(x), out=3mixtures)
}

model LinearTransformerSample(@dtype(:float32) first: [N]; length: int = 784, dim: int = 256,
                              layers: int = 8, heads: int = 8, hidden: int = 1024,
                              mixtures: int = 10) -> (image: [N, length]) {
    """
    Draws images pixel by pixel with the recurrent form, from the first pixel (0 for MNIST). A
    mixture is chosen with Gumbel noise, a logistic variable is drawn from it and rounded to a
    whole pixel value, which the next step reads.
    """
    let W = dim / heads
    s = zeros([layers, N, heads, W, W])
    z = zeros([layers, N, heads, W])
    pixel = first
    drawn = scan position in SinusoidalPositions(arange(length - 1); dim=dim / 2) {
        x = Concat(Embedding(round(pixel); num=256, dim=dim / 2),
                   Expand(position, [N, dim / 2]), axis=1)
        (ss, zs) = for i in 0:layers {
            (x, si, zi) = LinearCell(x, s[i], z[i]; heads, hidden)
            yield (si, zi)
        }
        s = Stack(ss..., axis=0)
        z = Stack(zs..., axis=0)
        y = Linear(LayerNorm(x), out=3mixtures)
        gumbel = -log(-log(random_uniform_like(y[:, 0:mixtures], low=1e-7)))
        choice = Unsqueeze(ArgMax(y[:, 0:mixtures] + gumbel, axis=1), axis=1)
        mean = GatherElements(y[:, mixtures:2mixtures], choice, axis=1)
        scale = ELU(GatherElements(y[:, 2mixtures:3mixtures], choice, axis=1)) + 1.0001
        u = random_uniform_like(mean, low=1e-7)
        value = round((mean + scale .* (log(u) - log(1.0 - u)) + 1.0) / 2 * 255)
        pixel = Squeeze(min(max(value, 0), 255), axis=1)
        yield pixel
    }
    image = Concat(Unsqueeze(first, axis=1), drawn', axis=1)
}

layer RandomFeatures(x: [N, H, T, W], projections: [M, W]; axes: (int...)) -> (y: [N, H, T, M]) {
    """
    Positive random features for the softmax (Performer, Lemma 1): on average over the random
    `w ~ N(0, 1)`, `exp(w q - |q|²/2) exp(w k - |k|²/2) = exp(q k)`. The maximum over `axes` keeps
    the exponential in range; its factor cancels in the division by the normalizer.
    """
    x = x / W^0.25                                                        # softmax(q k / √W)
    p = x * projections'
    y = exp(p .- Sum(x .* x, axes=-1, keepdims=true) / 2 .- Max(p; axes, keepdims=true)) + 1e-6
}

layer PerformerAttention(x: [N, T, D]; heads: int, features: int, kernel: enum(:softmax, :relu))
    -> (y: [N, T, D]) {
    """
    FAVOR+: linear attention whose features approximate the softmax, or with `ReLU(x) + 0.001` as
    features (generalized attention). The projections are drawn with orthogonal rows in every
    block of `W` rows, and drawn again from time to time in training.
    """
    let W = D / heads
    q = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, W)], [N, heads, T, W])
    k = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, W)], [N, heads, T, W])
    v = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, W)], [N, heads, T, W])
    if kernel == :softmax {
        state projections: [features, W]
        q = RandomFeatures(q, projections; axes=-1)
        k = RandomFeatures(k, projections; axes=(-2, -1))
    } else {
        q = ReLU(q) + 0.001
        k = ReLU(k) + 0.001
    }
    a = q * (k' * v) ./ (q * Sum(k, axes=2, keepdims=true)')
    y = Linear(Rearrange(a, [N, heads, T, W], [N, T, (heads, W)]), out=D, use_bias=false)
}

model Performer(@dtype(:int64) ids: [N, T]; vocab: int = 29, dim: int = 512,
                layers: int = 36, heads: int = 8, hidden: int = 1024, features: int = 256,
                kernel: enum(:softmax, :relu) = :softmax, positions: int = 1024)
    -> (logits: [N, T, vocab]) {
    """
    Performer for protein sequences (its paper, §4.4), trained to predict masked amino acids.
    """
    x = Embedding(ids; num=vocab, dim) .+ Embedding(arange(T); num=positions, dim)
    for i in 0:layers {
        x = x + PerformerAttention(LayerNorm(x, eps=1e-6); heads, features, kernel)
        x = x + MLP(LayerNorm(x, eps=1e-6); hidden, act=GELU(; approximate=:tanh))
    }
    logits = Linear(LayerNorm(x, eps=1e-6), out=vocab)
}
```

- **Fidelity:** faithful to the two papers' models. `LinearTransformer` is the MNIST model of §4.2.1
  with the authors' released weights: 6,359,070 parameters = the checkpoint's 6,459,294 minus the
  100,224 values of its fixed position table, which the block computes instead.
  `LinearTransformerSample` is the same model written as the recurrence of Equations 16 to 20, with
  the sampling of the released notebook. `Performer` is the 36-layer protein model of its §4.4:
  76,181,533 parameters and 589,824 values of random projections, which are drawn once and then kept
  (`state`), as the reference does between redraws.
- **Linear attention:** `S_t` and `Z_t` are the prefix sums of Equations 10 to 12, so the parallel
  form of the block and the recurrent form of `LinearCell` compute the same function; `1e-6` is
  added to the normalizer before the division, as in `linear_attention.py`. The layers are
  post-norm, as the authors' `TransformerEncoderLayer`, with one final layer norm.
- **FAVOR+:** the features of Lemma 1, `exp(ω q/⁴√W − |q|²/2√W)` with the maximum of the row (and of
  the whole key matrix) subtracted for range, plus `1e-6`; the factor `1/√features` cancels in the
  division and is left out. `:relu` is the generalized attention of the paper's appendix,
  `ReLU(x) + 0.001`, which is what the protein results use. The projections are a `state`, so the
  orthogonal draw of `GaussianOrthogonalRandomMatrix` and the redrawing during training stay outside
  the graph; `features` of them are 256 by default, which for 64-wide heads is four orthogonal
  blocks.
- **Left out:** dropout 0.1, the logistic likelihood that turns the mixture into bits per pixel, the
  tokenizers and the masking of the protein model, and the causal form of FAVOR+ (the same prefix
  sums as in `LinearLayer`).
- **Std ops:** `ELU`, `Rearrange`, `Linear`, `CumSum`, `Unsqueeze`, `Squeeze`, `Sum`, `LayerNorm`,
  `MLP`, `ReLU`, `Concat`, `Embedding`, `Expand`, `SinusoidalPositions`, `arange`, `zeros`, `round`,
  `Stack`, `log`, `random_uniform_like`, `ArgMax`, `GatherElements`, `min`, `max`, `exp`, `Max`,
  `GELU`.
- **Local layers:** `LinearLayer`, `LinearCell`, `RandomFeatures` and `PerformerAttention`.
- **ONNX:** the three models export with `sinnd-onnx` at opset 23 / IR 11 (334, 32 and 1,825 nodes);
  the sampler needs `--opset 21` or lower, since onnxruntime has no kernel for the opset 22
  `RandomUniformLike`. With the released MNIST weights the parallel model matches a transcription of
  `causal_linear_attention.py` to 2.4e-6 for one pixel and 2.3e-4 for 50, and the prefix sums of 783
  pixels agree with a 64-bit computation better than the 32-bit reference does (mean 2.2e-3 against
  4.5e-3, maximum 0.7 against 1.7 on logits of range ±23). 16 test images cost 0.58 bits per pixel.
  The sampler draws recognizable digits; with the same noise given to every step it follows a
  transcription of the recurrence up to pixel 143 of 784 and then parts from it, where the rounding
  of a drawn value falls on a different side. The Performer matches a transcription of
  `fast_attention.py` within 1.4e-6 at a reduced size for both feature maps.

## References

- **Paper:** Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret, "Transformers
  are RNNs: Fast Autoregressive Transformers with Linear Attention", ICML 2020.
  <https://arxiv.org/abs/2006.16236>
- **Paper (Performer):** Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song,
  Andreea Gane, et al., "Rethinking Attention with Performers", ICLR 2021.
  <https://arxiv.org/abs/2009.14794>
- **Code:** <https://github.com/idiap/fast-transformers> (MIT; `attention/linear_attention.py`,
  `attention/causal_linear_attention.py`, `recurrent/attention/self_attention/linear_attention.py`)
  and <https://github.com/google-research/google-research/tree/master/performer> (Apache-2.0,
  `fast_attention/jax/fast_attention.py`)
- **Reference implementation:** the authors' notebook with the released MNIST weights,
  <https://linear-transformers.com/>, and the protein model of
  <https://github.com/google-research/google-research/tree/master/protein_lm>
- **Further reading:** Sinong Wang, Belinda Z. Li, Madian Khabsa, Han Fang, Hao Ma, "Linformer:
  Self-Attention with Linear Complexity", 2020, <https://arxiv.org/abs/2006.04768>; Hao Peng et al.,
  "Random Feature Attention", ICLR 2021, <https://arxiv.org/abs/2103.02143>; Songlin Yang, Bailin
  Wang, Yikang Shen, Rameswar Panda, Yoon Kim, "Gated Linear Attention Transformers with
  Hardware-Efficient Training", ICML 2024, <https://arxiv.org/abs/2312.06635>
