---
name: Hyena
aliases: [Hyena Hierarchy, Hyena operator]
authors: [Michael Poli, Stefano Massaroli, Eric Nguyen, Daniel Y. Fu, Tri Dao, et al.]
organization: [Stanford University, Mila and Université de Montréal]
published: 2023-02-21
venue: ICML 2023
field: sequence
fields: [language, vision/classification]
tags: [decoder, language-model, long-convolution, implicit-filter, gated, fft, subquadratic, linear-time, attention-free]
parameters:
  Hyena small (153M): 153.7M
license: Apache-2.0 (code), BSD-3-Clause (weights)
sinnd: faithful
---

# Hyena

Hyena is a subquadratic drop-in replacement for self-attention built from a recurrence of implicitly
parametrized long convolutions and data-controlled elementwise gating. It reaches Transformer
quality on synthetic recall, WikiText-103 and The Pile with fewer training FLOPs and much lower cost
at long sequence lengths. StripedHyena later combined Hyena blocks with attention in a 7B language
model.

## Purpose and applications

Self-attention lets every position read every other position, but its cost grows quadratically with
the sequence length, which limits the context a Transformer can process. Subquadratic alternatives
such as sparse, low-rank or linear-attention approximations, and state-space layers needed some
dense attention layers to match Transformers. Hyena asks whether two subquadratic operations, long
convolutions and elementwise products, are enough for the quality of attention, with an unrestricted
context and a number of parameters that does not depend on the length.

The paper defines an order-`N` recurrence of `N + 1` linear projections with long convolutions
between the gating steps, parametrizes the filters with a small neural network evaluated at time
positions, and evaluates the convolutions with FFTs in `O(N L log L)` time. It solves synthetic
associative recall on sequences of 131k tokens, matches the perplexity of GPT on WikiText-103 and
The Pile, and matches ViT on ImageNet. Its main use since then is in genomics: HyenaDNA applies the
operator to genomic sequences, and StripedHyena-7B is a hybrid decoder that interleaves Hyena blocks
with rotary grouped-query attention.

## Key innovations

- **Hyena recurrence (Definition 3.1, Eq. 4):** given projections `(v, x_1, ..., x_N)` and learned
  filters `h_1, ..., h_N`, the operator runs `z_1 = v`, `z_{n+1} = x_n ⊙ (h_n * z_n)` and returns
  `y = z_{N+1}`. It is linear in `v` and can be written as the matrix product
  `H(u) = D_{x_N} S_{h_N} ... D_{x_1} S_{h_1}`, where `D_x` is a diagonal data-controlled gating
  matrix and `S_h` is a causal Toeplitz convolution matrix (Section 3.2). H3 is the order-2 case
  with state-space convolution kernels and GSS is the order-1 case (Remark 3.2); the recurrence
  generalizes both to more gating steps with free-form implicit filters.
- **Subquadratic FFT evaluation:** each long convolution is computed with zero-padded FFTs, so an
  order-`N` recurrence costs `O(N L log_2 L)` time per operator (Remark 3.1); an order-`N` layer
  over width `D` costs `O(N D L (log_2 L + D))` (Proposition 3.2). Causality is preserved when every
  filter is causal (Proposition 3.1); with FFT convolution it only needs the filter evaluated on
  `t = 0..L-1` and zero-padding to `2L - 1`. The context is not restricted by a local window: any
  element of `v` can reach any output position (Remark 3.3).
- **Implicit long filters (Section 3.3, Eq. 7):** a filter is a shallow feed-forward network
  evaluated on positional encodings, `h_t = Window(t) · (FFN ∘ PositionalEncoding)(t)`, with
  high-frequency sine activations and an exponential decay window `exp(-α t)` whose rate differs
  between the channels. The filters are as long as the text, while the number of parameters does not
  depend on the length.


## Architecture

Reference variant: the released Hyena small with 153M parameters: 18 pre-norm blocks of width 864, a
feed-forward width of 1,728, operators of order 2, texts of up to 2,048 tokens and the GPT-2
vocabulary padded to 50,264 entries, tied with the output head. There are no position embeddings in
the residual stream.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the GPT-2 tokenizer | `[N, T]` |
| Embedding | learned 50,264 × 864 table, tied with the output head | `[N, T, 864]` |
| 18 blocks, Hyena | layer norm; linear 864 → 2,592; causal depthwise convolution with kernel 3; split into `x2`, `x1`, `v` | `[N, T, 864]` each |
| | `v ⊙ x1`, then a causal convolution of every channel with its own filter of 2,048 steps, plus a learned multiple of its input | `[N, T, 864]` |
| | multiply by `x2`, linear 864 → 864, residual | `[N, T, 864]` |
| 18 blocks, feed-forward | layer norm; 864 → 1,728, GELU (tanh form), → 864; residual | `[N, T, 864]` |
| Output | layer norm, product with the transposed token table | `[N, T, 50264]` |

The filters are not stored but computed: a table with 33 features per position (the time and 16
waves as cosine and sine, trained further from there) passes a network 33 → 64 → 64 → 64 → 864 with
sine activations, whose 64 frequencies are learned and shared by the three activations. The filter
of a shorter text is the beginning of the full one. In the code, an operator of order `N` has
`N - 1` long filters; the short convolution takes the place of the first one of the definition.

The paper multiplies the filters by a window that fades each channel at its own rate. The code has
it as an option: the training configuration turns it on, the evaluation configuration of the
released model turns it off, and the released weights predict text better without it (see the notes
of the block).

Table A.4 of the paper lists 125M (12 blocks, width 768, feed-forward 3,072), 125M-slim (18, 768,
1,536), 153M (18, 864, 1,728), 355M (36, 1,024, 2,048) and 1.3B (36, 2,048, 4,096), all with filter
networks of width 64 and sine frequency 14.

## Features

- **Unrestricted context:** every token can reach every later one; the paper trains a language model
  on PG-19 with 16k tokens of context. The released model has a table for 2,048 positions.
- **Causal:** all convolutions look back only, so the model generates text token by token. The
  official code has no recurrent form; it computes the convolutions again for every token.
- **Other uses:** the paper also classifies images, with the operator in place of the attention of
  ViT.
- **Checkpoints:** Hyena small, trained on 150B tokens of The Pile; StripedHyena-Hessian-7B and its
  chat version StripedHyena-Nous-7B (Apache-2.0) with a context of 32k tokens.
- **Implementation:** PyTorch with FFT convolutions, optionally with fused CUDA kernels.

## Compute and data

- **Training data:** The Pile and WikiText-103 (GPT-2 tokenizer), PG-19, ImageNet-1k, and synthetic
  tasks (associative recall, majority, counting, in-context learning of functions, arithmetic).
- **Training cost:** The Pile runs use sequences of about 2K tokens and batch size 256 on one node
  of 8 A100 with 80 GB. The configuration of the released model trains for 300,000 steps.
- **Results, recall:** associative recall with 30 symbols on sequences of 30k, 64k and 131k tokens
  (Table 4.2): Hyena 100.0, 100.0 and 97.2%; H3 8.4, 4.3 and 0.6%; RWKV 12.4, 6.5 and 2.3%. A
  Transformer with FlashAttention reaches 32.4 and 26.7% and does not fit into memory at 131k.
- **Results, language:** WikiText-103 perplexity with 125M parameters (Table 4.3): Hyena of order 3
  18.6 (slim: 18.5), Transformer 18.6, hybrid H3 18.5, Performer 26.8. The Pile after 5, 10 and 15B
  tokens (Table 4.4): Hyena 153M 13.3, 11.8 and 11.1, GPT 125M 13.3, 11.9 and 11.2; Hyena 355M 11.3,
  9.8 and 9.2, GPT 355M 11.4, 9.8 and 9.1, with 3.93e19 against 4.77e19 FLOPs for the training on
  15B tokens. PG-19 with 16k tokens of context: 14.6.
- **Results, tasks:** SuperGLUE average of Hyena small (137B tokens): 41.5% zero-shot (GPT-Neo 125M
  43.8, RWKV 40.2) and 49.3% with three examples (49.1 and 43.0). LAMBADA 44.64%. ImageNet with
  patches of 16x16: 78.5% top-1 for Hyena-ViT (88M) and for ViT (87M).
- **Speed:** an operator of order 2 passes attention at 2,048 tokens and FlashAttention between
  4,096 and 8,192; it is 100x faster at 64k tokens.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Hyena-3, Hyena-3-slim | 2023 | Order 3: four projections and one more long convolution; used for WikiText-103 | — |
| Hyena-ViT | 2023 | Hyena operators in place of the attention of a Vision Transformer | — |
| HyenaDNA | 2023 | Genomic language model over single nucleotides with contexts of up to 1M tokens | — |
| Laughing Hyena | 2023 | Turns the trained filters into small state space models, so that generation has a constant cost per token | — |
| StripedHyena-7B | 2023 | 32 layers that alternate between Hyena blocks and attention with rotary positions; the long filters are state space models with 2 states; RMSNorm, untied head, 32k context | — |
| Evo | 2024 | StripedHyena for DNA, scaled to 7B parameters | — |

## Lineage

- **Predecessors:** [H3](h3.md), the case of order 2 with state space models as filters;
  [Attention Free Transformer](attention-free-transformer.md) and Gated State Spaces, with one
  convolution or average and one gate; [S4](s4.md), whose layer is a long convolution; CKConv, whose
  filters are computed by a network.
- **Successors:** HyenaDNA, StripedHyena and Evo. [Mamba](mamba.md) follows H3 in another direction
  and makes the state space model depend on the input.

## Strengths and weaknesses

### Strengths

- `O(N L log L)` operations for an operator of order `N` on `L` tokens; 100x faster than
  FlashAttention at 64k tokens.
- Solves associative recall on 131k tokens, where H3, RWKV and the Attention Free Transformer stay
  below 3%.
- Matches the perplexity of GPT on The Pile with up to 20% fewer FLOPs for the training (355M
  models).
- The filters are longer than those of convolutional networks, but their parameters do not grow with
  the length of the text except for the small position table.

### Weaknesses

- Generation is expensive: without a recurrent form every new token needs convolutions over the
  whole text. Laughing Hyena and StripedHyena approximate the filters by state space models for this
  reason.
- The position table limits the released model to texts of 2,048 tokens.
- The advantage over FlashAttention starts at 4,096 to 8,192 tokens, and fast training needs custom
  FFT kernels.
- Zero-shot SuperGLUE (41.5%) is below GPT-Neo 125M (43.8%), which was trained on twice as many
  tokens.

## SiNND

```sinnd
import std.nn

layer HyenaFilter(; length: int, channels: int, features: int, width: int, window: bool,
                  fast_decay: float = 0.3, slow_decay: float = 1.5) -> (k: [channels, length]) {
    """
    Long convolution filters of all channels as a function of time (paper §3.3): a network with sine
    activations reads features of every position (its time and `(features - 1) / 2` waves, which
    are trained further). With `window` every channel fades at its own rate and reaches 1% of
    its height after `fast_decay` to `slow_decay` of the longest text.
    """
    param positions: [length, features]
    param frequency: [width]
    h = sin(Linear(positions, out=width) .* frequency)
    for i in 0:2 {
        h = sin(Linear(h, out=width) .* frequency)
    }
    h = Linear(h, out=channels, use_bias=false)
    if window {
        let slow = -log(0.01) / slow_decay
        let fast = -log(0.01) / fast_decay
        rates = slow + (fast - slow) / (channels - 1) * arange(channels, step=1.0)
        time = arange(length, step=1.0) / (length - 1)
        h = h .* exp(-Unsqueeze(time, axis=1) .* rates)
    }
    k = h'
}

layer LongConvolution(x: [N, C, T], k: [C, L]) -> (y: [N, C, T]) {
    """Causal convolution of every channel with its own filter by FFTs; `T` is at most `L`."""
    param skip: [C]
    (xr, xi) = RFFT(x; length=2L)
    (kr, ki) = RFFT(k; length=2L)
    y = IRFFT(xr .* kr .- xi .* ki, xr .* ki .+ xi .* kr; length=2L)[:, :, 0:T]
    y = y .+ Unsqueeze(skip, axis=1) .* x
}

layer HyenaOperator(x: [N, T, D]; order: int, length: int, features: int, width: int,
                    window: bool) -> (y: [N, T, D]) {
    """
    Hyena operator (paper Definition 3.1): `order` + 1 projections of the input, each through a short
    causal convolution. The last one is multiplied by the next projection and convolved, `order`
    times; the last multiplication has no convolution after it.
    """
    let total = (order + 1) * D
    u = Conv(Linear(x, out=total)', out=total, kernel=3, pad=(2, 0), groups=total)
    filters = HyenaFilter(; length, channels=(order - 1) * D, features, width, window)()
    v = u[:, order * D:total]
    for i in 0:order - 1 {
        let j = order - 1 - i
        # the filters of the steps are neighbors for every channel
        k = Gather(filters, arange(D) * (order - 1) + i)
        v = LongConvolution(v .* u[:, j * D:(j + 1) * D], k)
    }
    y = Linear((v .* u[:, 0:D])', out=D)
}

model Hyena(@dtype(:int64) ids: [N, T]; vocab: int = 50264, dim: int = 864, layers: int = 18,
            hidden: int = 1728, order: int = 2, length: int = 2048, features: int = 33,
            width: int = 64, window: bool = false)
    -> (logits: [N, T, vocab]) {
    """
    Hyena small, 153M: blocks of a Hyena operator and a feed-forward network. `logits[:, t]`
    scores the token after `ids[:, t]`; a text has at most `length` tokens.
    """
    param words: [vocab, dim]
    x = Gather(words, ids)
    for i in 0:layers {
        x = x + HyenaOperator(LayerNorm(x); order, length, features, width, window)
        x = x + MLP(LayerNorm(x); hidden, act=GELU(; approximate=:tanh))
    }
    logits = LayerNorm(x) * words'
}
```

- **Fidelity:** faithful to the released Hyena small and the official layers, with any order. Texts
  have at most `length` tokens. Left out: dropout and the options of the official operator for
  heads, blocks and mixing between the steps; the official code has no generation script.
- **Checked:** with the released weights the logits differ by at most 2.4e-5 (range -26 to 30) from
  a transcription of the official operator, for texts of 1 to 400 tokens, with the same most
  probable token everywhere. With the window they agree within 2.7e-5, and an operator of order 3
  with random weights within 6e-7.
- **Window:** without the window, as in the evaluation configuration, the released model has the
  lower perplexity on all seven texts tried (e.g. 23.3 against 27.0, 38.4 against 41.9).
  `window=true` is the filter of the paper with the default rates of the code; the checkpoint stores
  rates for `slow_decay=1.0`.
- **Parameters:** 153,700,416: token table 43.4M, 18 blocks of 6,126,144 and the last norm. A block
  has the projections (2,242,080 and 747,360), the short convolution (10,368), the position table
  (67,584), the filter network (65,856, with one vector of frequencies for its three activations),
  the multiple of the input (864), the feed-forward network (2,988,576) and two norms (3,456).
- **Std ops:** `sin`, `Linear`, `arange`, `exp`, `Unsqueeze`, `RFFT`, `IRFFT`, `Conv`, `Gather`,
  `LayerNorm`, `MLP`, `GELU`.
- **Local layers:** `HyenaFilter`, `LongConvolution` and `HyenaOperator`.
- **ONNX:** exports with `sinnd-onnx` with 1,373 nodes. The filters are part of the graph and
  computed on every run; the convolutions use `DFT` with 4,096 points, whatever the length of the
  text.

## References

- **Paper:** Michael Poli, Stefano Massaroli, Eric Nguyen, Daniel Y. Fu, Tri Dao, Stephen Baccus,
  Yoshua Bengio, Stefano Ermon, Christopher Ré, "Hyena Hierarchy: Towards Larger Convolutional
  Language Models", 2023. <https://arxiv.org/abs/2302.10866>
- **Code:** <https://github.com/HazyResearch/safari> (Apache-2.0)
- **Reference implementation:** released weights
  <https://huggingface.co/Zymrael/hyena-small-150b-tok>; StripedHyena
  <https://github.com/togethercomputer/stripedhyena> and
  <https://huggingface.co/togethercomputer/StripedHyena-Hessian-7B>
- **Further reading:** Eric Nguyen, Michael Poli, Marjan Faizi, Armin Thomas, Callum Birch-Sykes, et
  al., "HyenaDNA: Long-Range Genomic Sequence Modeling at Single Nucleotide Resolution", NeurIPS
  2023. <https://arxiv.org/abs/2306.15794>; Stefano Massaroli, Michael Poli, Daniel Y. Fu, Hermann
  Kumbong, Rom N. Parnichkun, et al., "Laughing Hyena Distillery: Extracting Compact Recurrences
  From Convolutions", 2023. <https://arxiv.org/abs/2310.18780>
