---
name: Based
aliases: [BASED]
authors: [Simran Arora, Sabri Eyuboglu, Michael Zhang, Aman Timalsina, Silas Alberti, et al.]
organization: [Stanford University, University at Buffalo]
published: 2024-02-28
venue: ICML 2024 (ES-FoMo workshop)
field: sequence
fields: [language]
tags: [linear-attention, taylor-feature-map, sliding-window-attention, hybrid, gated-convolution, rotary-embedding, linear-time, constant-memory, language-model, decoder, open-weights]
parameters:
  Based-360M: 362.6M
  Based-1.3B: 1.35B
license: MIT
sinnd: faithful
---

# Based

Based (BASED) is a hybrid sequence model of linear attention with second-order Taylor features,
softmax attention in a small window and gated short convolutions. The paper shows a tradeoff between
the memory of a model during generation and its ability to recall, and that these simple layers use
a state of fixed size better than Mamba.

## Purpose and applications

Transformers recall information from their whole context but keep a key-value cache that grows with
the sequence length, while recurrent and state space models keep a fixed state and recall less.
Based studies this tradeoff directly (Section 3): the size of the recurrent state limits recall, and
neither linear attention alone nor a sliding window alone sits on a good point of the frontier. The
paper combines them: linear attention mixes all tokens with a state of fixed size, small windows add
exact local attention, and gated convolutions add precise short shifts between tokens. The resulting
language models are as good as Mamba in perplexity and better in tasks that need recall, and
generate up to 24 times faster than a Transformer with FlashAttention-2 at 1.3B parameters. The
released models are meant for research on efficient architectures.

## Key innovations

- **Recall-memory tradeoff**: the paper measures associative recall against the state size of linear
  attention, sliding window attention, Mamba and other efficient models (Figures 1-2) and finds that
  accuracy rises with the size of the state in all of them. A theorem gives a lower bound on the
  state that any recurrent model needs for exact recall.
- **2nd-order Taylor feature map**: a parameter-free feature map
  `phi(x) = [1, x / sqrt(sqrt(d')), (x x') / sqrt(2 d')]` on projected queries and keys gives
  `phi(q)' phi(k) = 1 + q'k / sqrt(d') + (q'k)^2 / (2 d')`, the second-order Taylor approximation of
  the softmax kernel `exp(q'k / sqrt(d'))` (Section 4.1, Eq. 4). Queries and keys are projected to
  `d' = 16` channels per head, which gives 273 features, so the state grows without more parameters.
- **Small windows and gated convolutions**: softmax attention over the last 64 tokens (128 in the
  released 1.3B model), a size that suits the matrix units of GPUs, and gated convolutions of width
  3 (Section 4.2, Appendix C). About 20% of the layers are linear attention, 20% attention in a
  window and 60% convolutions.
- **GPU kernels that save memory traffic** (Section 5, Appendix B): they compute the features on the
  fly and treat blocks of 16 tokens with the quadratic form and all earlier tokens with the state.
  At 1.3B the model reads a prompt 56% faster than a Transformer with FlashAttention-2 on an H100.

## Architecture

Reference variant: the released 360M model: 27 blocks of width 1,024 with 16 heads. Blocks 1, 6, 11,
16 and 21 (from 0) have linear attention, blocks 2, 7, 12, 17 and 22 attention in a window and the
other 17 gated convolutions.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the GPT-2 tokenizer, 50,257 tokens | `[N, T]` |
| Embedding | learned table with 50,264 rows, shared with the output | `[N, T, 1024]` |
| 27 blocks | RMS norm, then one of three mixers, residual | `[N, T, 1024]` |
| – linear attention | queries and keys of 16 channels per head, values of 64; features `φ` of 273 channels; `Σ_{j≤i} φ(q_i)·φ(k_j) v_j / Σ_{j≤i} φ(q_i)·φ(k_j)`; linear 1,024 → 1,024 | state `[N, 16, 273, 65]` |
| – window | softmax attention of each token to itself and the 64 tokens before it, rotary positions; linear 1,024 → 1,024 | keys and values `[N, 64, 2048]` |
| – convolution | linear 1,024 → 2,048 twice; causal depthwise convolution with kernel 3 and SiLU of one, times the other; linear 2,048 → 1,024 | `[N, T, 1024]`, inputs `[N, 2, 2048]` |
| | RMS norm; SwiGLU 1,024 → 2,048 → 1,024, residual | `[N, T, 1024]` |
| Output | RMS norm, product with the token table | `[N, T, 50264]` |

Only the convolution blocks have biases (in both projections). Linear attention sees no positions;
order enters through the causal sums and the other layers. The state of linear attention is the sum
of `φ(k_j) v_jᵀ` and, for the normalizer, of `φ(k_j)`.

The 1.3B model has 36 blocks of width 1,792 with 16 heads of 112 channels, linear attention in
blocks 1, 6, 11, 16, 21, 27 and 33, windows of 128 tokens in blocks 2, 7, 12, 17, 22, 28 and 34 and
22 convolutions.

## Features

- **Inputs:** text of the GPT-2 tokenizer; the paper also trains models of DNA.
- **Constant-state decoding:** all states of the 360M model together hold 2.14M numbers (8.6 MB in
  32 bits), those of the 1.3B model 6.82M (27 MB), however long the text is.
- **Released weights:** `hazyresearch/based-360m` and `based-1b` (10B tokens of the Pile, MIT),
  `based-360M-30B` (30B tokens, Apache-2.0) and `based-1b-50b` (50B tokens), with Transformers and
  Mamba models trained on the same data.
- **Implementation:** the official code uses FlashAttention for the windows and CUDA kernels for
  linear attention; Flash Linear Attention and ThunderKittens have further kernels.

## Compute and data

- **Training data:** the Pile (Gao et al., 2020) tokenized with the GPT-2 tokenizer; 10B, 30B or 50B
  tokens in the same order for all compared models.
- **Training cost:** Table 7 settings: Adam with beta (0.9, 0.95), epsilon 1e-8, bfloat16, 1% warmup
  and cosine decay, learning rate 8e-4 with minimum 8e-5, global batch 256 and weight decay 0.1, on
  A100 80GB GPUs; no wall-clock time is reported.
- **Results:** on the Pile test set, Based 360M/10B reaches 8.65 perplexity (Transformer++ 8.39,
  Mamba 8.64), 2.07 on the associative-recall slice (1.87, 2.21) and 43.03 average on the LM-Eval
  common-sense tasks (44.08, 43.51). Based 1.35B/50B reaches 6.30 perplexity (Transformer++ 6.28,
  Mamba 6.28), recall slice 1.71 (1.65, 1.74), SWDE 64.45 (76.50, 52.75), FDA 30.40 (80.47, 18.51),
  SQuAD 41.62 (43.47, 35.92) and common-sense average 53.81 (53.33, 53.50), which the paper sums up
  as 10.36 points more than Mamba in tasks that need recall. On one H100 at 1.35B parameters
  (prompts of 4,096 tokens, 2,048 generated) Based reaches 161.71 prefill and 24.28 generation
  tokens/ms against 103.50/0.99 for Transformer++ with FlashAttention-2 and 112.22/25.69 for Mamba;
  at 360M with prompts of 16,384 tokens it reaches 514.57/47.23 against 207.77/23.82 and
  267.09/39.95. The paper also reports DNA modeling on HG38 (Table 4) and ablations of feature map,
  feature dimension, window size and layer mix (Table 6).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Based 360M 30B | 2024 | same graph trained for 30B Pile tokens; `hazyresearch/based-360M-30B` | — |
| Based 1.3B | 2024 | 36 blocks of width 1,792, 7 layers with linear attention, 7 with windows of 128 tokens and 22 convolutions | — |
| Input-dependent decay | 2024 | Linear attention with fixed decays per head, scaled by a projection of the token (Appendix C) | — |

## Lineage

- **Predecessors:** [Linear Transformer](linear-transformer.md) (linear attention with features and
  a state), the Taylor features of Zhang et al. (2024), [Longformer](longformer.md) and
  [Mistral](mistral.md) (attention in a window), and [H3](h3.md) and [Hyena](hyena.md) (gated
  convolutions, which the same group reduced to BaseConv in "Zoology").
- **Successors:** none that keep all three layers. Other hybrids of attention with a layer of
  constant state are [Griffin](griffin.md), [Jamba](jamba.md) and
  [Gated DeltaNet](gated-deltanet.md) with sliding windows.

## Strengths and weaknesses

### Strengths

- Simple layers without a decay; the Taylor features enlarge the state without parameters.
- Strong recall for its state size: with only 5 linear layers and 5 local-window layers out of 27,
  the 360M model has 2.07 Pile associative-recall perplexity against Mamba's 2.21 (Transformer++
  1.87), and the 1.35B/50B model beats Mamba by 10.36 accuracy points on recall tasks.
- Fast: 56% faster on prompts and 24 times faster in generation than a Transformer with
  FlashAttention-2 at 1.3B, both on an H100.

### Weaknesses

- Still trails full attention on recall-heavy and knowledge tasks: at 1.35B/50B SWDE is 64.45
  against 76.50 for Transformer++ and FDA 30.40 against 80.47; Pile perplexity is slightly higher
  (6.30 against 6.28).
- The state of linear attention is large, 0.28M values per layer at 360M and 0.49M at 1.3B.
- The speed depends on kernels written for this model.
- The features grow with the square of the key width, which limits queries and keys to 16 channels
  per head.

## SiNND

```sinnd
import std.nn

layer TaylorFeatures(x: [N, H, T, K]) -> (y: [N, H, T, 1 + K + K^2]) {
    """
    Second-order Taylor features `φ(x)` with `φ(q)·φ(k) = 1 + s + s² / 2`, the start of the series
    of `exp(s)` for the attention score `s = q·k / √K` (paper Eq. 4): a one, `x` and all products
    of two channels.
    """
    one = ones([N, H, T, 1])
    products = Unsqueeze(x, axis=-1) .* Unsqueeze(x, axis=-2)
    products = Rearrange(products, [N, H, T, K, L], [N, H, T, (K, L)])
    y = Concat(one, x / K^0.25, products / sqrt(2.0 * K), axis=-1)
}

layer LinearAttention(x: [N, T, D], sums: [N, H, F, V]; keys: int)
    -> (y: [N, T, D], next_sums: [N, H, F, V]) {
    """
    Causal linear attention with Taylor features. `sums` holds the sum of `φ(k) v'` over all tokens
    before `x`; the last column of the values is 1 and collects the sum of `φ(k)`, by which the
    output is divided.
    """
    let width = V - 1
    q = Linear(x, out=H * keys, use_bias=false)
    k = Linear(x, out=H * keys, use_bias=false)
    v = Linear(x, out=H * width, use_bias=false)
    q = TaylorFeatures(Rearrange(q, [N, T, (H, K)], [N, H, T, K]))
    k = TaylorFeatures(Rearrange(k, [N, T, (H, K)], [N, H, T, K]))
    v = Rearrange(v, [N, T, (H, U)], [N, H, T, U])
    v = Concat(v, ones([N, H, T, 1]), axis=-1)
    order = arange(T)
    causal = Unsqueeze(order, axis=1) .>= order
    read = Where(causal, q * k', 0.0) * v + q * sums
    heads = read[:, :, :, 0:width] ./ (read[:, :, :, width:V] + 1e-12)
    y = Linear(Rearrange(heads, [N, H, T, U], [N, T, (H, U)]), out=D, use_bias=false)
    next_sums = sums + k' * v
}

layer WindowAttention(x: [N, T, D], cache: [N, W, E], @dtype(:float32) start: [1]; heads: int)
    -> (y: [N, T, D], next_cache: [N, W, E]) {
    """
    Softmax attention of every token to itself and the `W` tokens before it, with rotary positions.
    `cache` holds the keys and values of the `W` tokens before `x`, whose first token has the
    position `start`; entries before the start of the text are not read.
    """
    let head_dim = D ÷ heads
    at = start + arange(T, step=1.0)
    from = start - W + arange(W + T, step=1.0)
    (cos_cache, sin_cache) = RotaryCache(Expand(at, [N, T]); dim=head_dim)
    (q, k, v) = Split(Linear(x, out=3D, use_bias=false), (D, D, D), axis=-1)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads)
    text = Concat(cache, Concat(k, v, axis=-1), axis=1)
    (k, v) = Split(text, (D, D), axis=-1)
    distance = Unsqueeze(at, axis=1) .- from
    visible = (distance .>= 0.0) .& (distance .<= W) .& (from .>= 0.0)
    mask = Where(visible, 0.0, -inf)
    y = Linear(ScaledDotProductAttention(q, k, v, mask; heads), out=D, use_bias=false)
    next_cache = text[:, T:end]
}

layer BaseConv(x: [N, T, D], window: [N, C, W]) -> (y: [N, T, D], next_window: [N, C, W]) {
    """
    Gated convolution (paper Appendix C): a depthwise convolution over the current and the `C`
    previous steps and SiLU, multiplied by a second projection. `window` holds the inputs of the
    convolution before `x`.
    """
    (u, gate) = Split(Linear(x, out=2W), (W, W), axis=-1)
    text = Concat(window, u, axis=1)
    u = SiLU(Conv(text', out=W, kernel=C + 1, groups=W, use_bias=false)')
    y = Linear(u .* gate, out=D)
    next_window = text[:, T:end]
}

layer Decoder(x: [N, T, D], windows: [A, N, C, W], sums: [B, N, H, F, V], caches: [G, N, S, E],
              @dtype(:float32) start: [1]; layers: int, linear: (int...), sliding: (int...),
              keys: int, hidden: int, eps: float)
    -> (y: [N, T, D], next_windows: [A, N, C, W], next_sums: [B, N, H, F, V],
        next_caches: [G, N, S, E]) {
    """
    `layers` blocks of a mixer and SwiGLU, each after a normalization, and the final norm. The
    mixer is linear attention in the blocks `linear`, attention in a window in the blocks
    `sliding` and a gated convolution in all others. `start` is the position of the first token.
    Every block takes the first state of its kind and appends the new one.
    """
    for i in 0:layers {
        let is_linear = for a in linear {
            yield ifelse(a == i, 1, 0)
        }
        let is_sliding = for a in sliding {
            yield ifelse(a == i, 1, 0)
        }
        h = RMSNorm(x; eps)
        if sum(is_linear) > 0 {
            (h, next) = LinearAttention(h, sums[0]; keys)
            sums = Concat(sums[1:end], Unsqueeze(next, axis=0), axis=0)
        } else if sum(is_sliding) > 0 {
            (h, next) = WindowAttention(h, caches[0], start; heads=H)
            caches = Concat(caches[1:end], Unsqueeze(next, axis=0), axis=0)
        } else {
            (h, next) = BaseConv(h, windows[0])
            windows = Concat(windows[1:end], Unsqueeze(next, axis=0), axis=0)
        }
        x = x + h
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
    }
    y = RMSNorm(x; eps)
    next_windows = windows
    next_sums = sums
    next_caches = caches
}

layer EmptyStates(ids: [N, T]; dim: int, layers: int, linear: (int...), sliding: (int...),
                  heads: int, keys: int, window: int, kernel: int)
    -> (windows: [layers - len(linear) - len(sliding), N, kernel - 1, 2 * dim],
        sums: [len(linear), N, heads, 1 + keys + keys^2, dim ÷ heads + 1],
        caches: [len(sliding), N, window, 2 * dim]) {
    """The states of `Decoder` before the first token."""
    let convolutions = layers - len(linear) - len(sliding)
    windows = zeros([convolutions, N, kernel - 1, 2 * dim])
    sums = zeros([len(linear), N, heads, 1 + keys + keys^2, dim ÷ heads + 1])
    caches = zeros([len(sliding), N, window, 2 * dim])
}

model Based(@dtype(:int64) ids: [N, T]; vocab: int = 50264, dim: int = 1024, layers: int = 27,
            linear: (int...) = (1, 6, 11, 16, 21), sliding: (int...) = (2, 7, 12, 17, 22),
            heads: int = 16, keys: int = 16, window: int = 64, kernel: int = 3,
            hidden: int = 2048, eps: float = 1e-5) -> (logits: [N, T, vocab]) {
    """
    Based-360M. `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        linear: the blocks with linear attention.
        sliding: the blocks with attention in a window.
        keys: width of a query and of a key per head in linear attention.
        window: how many tokens before the current one the window has.
    """
    param words: [vocab, dim]
    (windows, sums, caches) = EmptyStates(ids; dim, layers, linear, sliding, heads, keys, window,
                                          kernel)
    (y, _, _, _) = Decoder(Gather(words, ids), windows, sums, caches, zeros([1]); layers, linear,
                           sliding, keys, hidden, eps)
    logits = y * words'
}

model BasedGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 50264, dim: int = 1024,
                    layers: int = 27, linear: (int...) = (1, 6, 11, 16, 21),
                    sliding: (int...) = (2, 7, 12, 17, 22), heads: int = 16, keys: int = 16,
                    window: int = 64, kernel: int = 3, hidden: int = 2048, eps: float = 1e-5,
                    max_new: int = 128, eos: int = 50256) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|endoftext|> or by `max_new`
    tokens. After the prompt every step reads only the last token and the states, whose size does
    not depend on the length of the text. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, linear, sliding, keys, hidden, eps)
    (windows, sums, caches) = EmptyStates(prompt; dim, layers, linear, sliding, heads, keys,
                                          window, kernel)
    (y, windows, sums, caches) = decoder(Gather(words, prompt), windows, sums, caches, zeros([1]))
    token = ArgMax(y[:, P - 1] * words', axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 1.0, start=P, step=1.0)
    while !All(ended), max=max_new - 1 {
        x = Gather(words, Unsqueeze(token, axis=1))
        (y, windows, sums, caches) = decoder(x, windows, sums, caches, step)
        token = Where(ended, eos, ArgMax(y[:, 0] * words', axis=-1))
        step = step + 1.0
        tokens = Where(arange(P + max_new, step=1.0) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released 360M model. The 1.3B models are the same block with
  `dim=1792`, `layers=36`, `linear=(1, 6, 11, 16, 21, 27, 33)`,
  `sliding=(2, 7, 12, 17, 22, 28, 34)`, `window=128` and `hidden=3584`. Left out: the GPU kernels,
  which compute the same function, and the input-dependent decay. The paper says that its models
  trained on 10B tokens use this decay; the released file and its configuration have none.
- **Checked:** with the released weights the scores differ by at most 1.1e-4 (range -16 to 23) from
  the quadratic form of the official code, for texts of 1 to 200 tokens, with the same most probable
  token everywhere. `BasedGenerate` gives the same tokens as this form run on the whole text again
  for every token.
- **Window:** the setting `window_size: 128` of the released 360M model means 64 tokens before the
  current one, so a token sees 65 keys; the paper describes a window of 64 with the current token.
- **Parameters:** 362,620,928: token table 51,470,336, 17 convolution blocks of 12,596,224, 5 blocks
  with linear attention of 8,914,944, 5 with windows of 10,487,808 and the last norm. The released
  file stores the token table twice.
- **Std ops:** `ones`, `Unsqueeze`, `Rearrange`, `Concat`, `sqrt`, `Linear`, `arange`, `Where`,
  `RotaryCache`, `Expand`, `Split`, `RotaryEmbedding`, `ScaledDotProductAttention`, `SiLU`, `Conv`,
  `RMSNorm`, `GatedMLP`, `zeros`, `Gather`, `ArgMax`, `All`.
- **Local layers:** `TaylorFeatures`, `LinearAttention`, `WindowAttention`, `BaseConv`, `Decoder`
  and `EmptyStates`.
- **ONNX:** both models export with `sinnd-onnx`: `Based` has 1,077 nodes without a loop,
  `BasedGenerate` 1,108 (2,147 with the loop body).

## References

- **Paper:** Simran Arora, Sabri Eyuboglu, Michael Zhang, Aman Timalsina, Silas Alberti, Dylan
  Zinsley, James Zou, Atri Rudra, Christopher Ré, "Simple linear attention language models balance
  the recall-throughput tradeoff", ES-FoMo workshop at ICML 2024. <https://arxiv.org/abs/2402.18668>
- **Code:** <https://github.com/HazyResearch/based>; later kernels in
  <https://github.com/HazyResearch/ThunderKittens>
- **Reference implementation:** the official code; released model
  <https://huggingface.co/hazyresearch/based-360m>
- **Further reading:** Simran Arora et al., "Zoology: Measuring and Improving Recall in Efficient
  Language Models", 2023. <https://arxiv.org/abs/2312.04927>
