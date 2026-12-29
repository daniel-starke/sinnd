---
name: RWKV
aliases: [RWKV-4, RWKV-5, RWKV-6, RWKV-7, Receptance Weighted Key Value, Eagle, Finch, Goose]
authors: [Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, et al.]
organization: [Generative AI Commons, EleutherAI]
published: 2023-05-22
venue: Findings of EMNLP 2023
field: sequence
fields: [language]
tags: [rnn, linear-attention, recurrence, token-shift, wkv, language-model, autoregressive, linear-time, constant-memory, open-weights]
parameters:
  RWKV-4 169M: 169.3M
  RWKV-4 430M: 430.4M
  RWKV-4 1.5B: 1.52B
  RWKV-4 3B: 2.98B
  RWKV-4 7B: 7.39B
  RWKV-4 14B: 14.15B
  RWKV-7 World 0.1B: 191.0M
compute:
  RWKV-4 169M: 0.261 GFLOPs @ one token
  RWKV-4 430M: 0.757 GFLOPs @ one token
  RWKV-4 1.5B: 2.82 GFLOPs @ one token
  RWKV-4 3B: 5.71 GFLOPs @ one token
  RWKV-4 7B: 14.37 GFLOPs @ one token
  RWKV-4 14B: 27.78 GFLOPs @ one token
license: Apache-2.0
sinnd: faithful
---

# RWKV

RWKV (Receptance Weighted Key Value) is a family of recurrent language models without attention that
train in parallel over time like a Transformer and generate text with a state of constant size.
RWKV-4 averages past values per channel with exponentially fading weights and was trained with up to
14B parameters; RWKV-7 keeps a matrix per head and updates it with a generalized delta rule.

## Purpose and applications

Transformer language models have two costs that grow with the context: quadratic time in the
sequence length during training, and a growing key-value cache during generation. Recurrent networks
decode in constant memory but are hard to parallelize over time. RWKV keeps a linear recurrence with
a fixed decay per channel, so it trains like a Transformer (all projections run in parallel over
time and only a cheap elementwise scan is sequential) and generates like an RNN. It is used for open
decoder-only language models (RWKV-4 checkpoints from 169M to 14B, plus instruction-tuned Raven and
multilingual World variants), and for generation with little memory. The family continues with
RWKV-5 Eagle, RWKV-6 Finch and RWKV-7 Goose, the current version, which the block shows as well.

## Key innovations

- **WKV recurrence:** a channel-wise vector replaces the attention matrix. Each output is a weighted
  average of all previous values and the current value,
  `wkv_t = (Σ_{i<t} e^{-(t-1-i)w + k_i} ⊙ v_i + e^{u+k_t} ⊙ v_t) / (Σ_{i<t} e^{-(t-1-i)w + k_i} + e^{u+k_t})`
  with learned per-channel decay `w` and current-token bias `u` (Eq. 16). It costs `O(TD)` time and
  `O(D)` memory per layer for `T` tokens of width `D`.
- **Token shift:** every projection input of the time- and channel-mixing blocks is the learned
  interpolation `μ ⊙ x_t + (1−μ) ⊙ x_{t-1}` (Eq. 11-15). It is a causal convolution of width 2 with
  one learned weight per channel.
- **Gated time and channel mixing:** time mixing projects token-shifted receptance, key and value
  vectors, applies WKV, gates by `sigmoid(r)` and projects out (Eq. 17). Channel mixing replaces the
  feed-forward network by two token-shifted projections, a `4D`-wide squared-ReLU hidden layer and a
  sigmoid gate (Eq. 18).
- **Two modes of one model:** in training all matrix products run in parallel over the sequence and
  a custom kernel computes the WKV recurrence; in generation the same formula updates the state
  token by token.
- **Small-init embedding and LayerNorm:** the embedding table starts with small values and is
  followed by an extra LayerNorm before the first block, which speeds up and stabilizes the training
  (paper §3.4).
- **Generalized delta rule** (RWKV-7): the state of a head is a matrix that maps keys to values.
  Every step fades it, removes a part of what is stored for the current key, and writes the new
  value. All rates are vectors that depend on the input.

## Architecture

Reference variant: RWKV-4 169M (paper Table 2 and the released `RWKV/rwkv-4-169m-pile` checkpoint):
12 blocks of width `D = 768`, channel-mixing hidden width `4D = 3,072`, GPT-NeoX vocabulary of
50,277 tokens, 1,024-token context and LayerNorm `eps` `1e-5`. The linear projections have no
biases, and there are no positional embeddings.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the GPT-NeoX tokenizer | `[N, T]` |
| Embedding | token table and extra LayerNorm (`ln0`/`pre_ln`) | `[N, T, 768]` |
| Time mixing ×12 | LayerNorm; token-shifted `r, k, v`; WKV recurrence per channel; sigmoid gate; output projection; residual | `[N, T, 768]` |
| Channel mixing ×12 | LayerNorm; token-shifted `k, r`; 768 → 3,072; squared ReLU; 3,072 → 768; sigmoid gate; residual | `[N, T, 768]` |
| Head | final LayerNorm; untied projection to the 50,277-token vocabulary | `[N, T, 50277]` |

The time-mixing sub-block of a block is
`x + W_o (sigmoid(W_r shift(h)) ⊙ WKV(W_k shift(h), W_v shift(h)))`, where `h` is the normalized
input and every projection has its own token shift. The trained vectors `time_decay` and
`time_first` are `ω` and `u`. The effective per-step decay factor is `exp(-exp(ω))`, so the paper's
`w` is `exp(ω)`. The code divides the sums of Eq. 16 by the largest weight so far, so that `exp(k)`
never overflows. The channel-mixing sub-block is
`x + sigmoid(W'_r shift(h)) ⊙ W'_v (ReLU(W'_k shift(h)))²` with a hidden width of `4D`. The number
of parameters is `2VD + 13D²L + D(11L + 4)` (paper Table 2), which gives 169,342,464 for
`V = 50,277`, `D = 768`, `L = 12`.

**RWKV-7** (2025) keeps the frame: token shift, time mixing, channel mixing. In time mixing every
head of 64 channels has a state `S` of 64 x 64 numbers, updated by
`S = S diag(w) - (S q)(a ⊙ q)ᵀ + v kᵀ` and read as `S r`. The decay `w`, the rate `a` and the output
gate come from small networks with 64 to 128 hidden channels, `q` is a scaled and normalized key,
and the values of the first layer are mixed into those of all later layers. The output is normalized
per head. Channel mixing has no gate any more. The World models have a vocabulary of 65,536 entries
and heads of 64 channels.

## Features

- **Constant memory:** a layer of RWKV-4 keeps five vectors (the last input of both sub-blocks, the
  two sums of the WKV average and their scale), whatever the length of the text; a layer of RWKV-7
  keeps a matrix of 64 x 64 per head and two vectors.
- **Context:** RWKV-4 is trained on 1,024 tokens and then fine-tuned on 2,048 (10B tokens), 4,096
  (100B) and 8,192 (100B tokens). Position enters only through the recurrence and the token shift.
- **Checkpoints:** RWKV-4 on the Pile with 169M to 14B parameters, the instruction-tuned Raven
  models, and the multilingual World models of the later versions; RWKV-7 World with 0.1B, 0.4B,
  1.5B and 2.9B, and the newer G1 series with up to 13.3B.
- **Implementation:** the official repository has PyTorch code with CUDA kernels for training and
  short reference programs in NumPy and PyTorch for inference; Hugging Face `transformers` has
  RWKV-4.

## Compute and data

- **Training data:** RWKV-4: one epoch of the Pile, about 330B tokens, with the GPT-NeoX tokenizer.
  RWKV-7 World: a multilingual corpus of 3.1T tokens; the models have seen 1.6T to 5.6T tokens,
  including the training of the older versions they continue.
- **Training cost:** no GPU hours reported. RWKV-4 trains on batches of 128 or 256 sequences of
  1,024 tokens; the loss of 45 models follows a scaling law in the compute with `r² = 0.994`.
- **Results:** on ARC, HellaSwag, LAMBADA and other zero-shot tasks RWKV-4 is close to Pythia, OPT
  and BLOOM models of similar compute (Fig. 5). Long Range Arena average 72.07 against 53.66 for the
  Transformer and 86.09 for S4; Path-X is not solved. Enwik8: 1.178 bits per character in the test
  for 12 layers of width 512, against 1.137 for a Transformer of that size. The World models of
  RWKV-7 with 1.5B and 2.9B reach 44.84% and 54.56% on MMLU according to the model card, against
  26.34% and 32.38% for RWKV-6 with 1.6B and 3.1B.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RWKV-4 430M / 1.5B / 3B / 7B / 14B | 2023 | Same block with 24 to 40 layers of width 1,024 to 5,120 | — |
| RWKV-4-Raven | 2023 | RWKV-4 fine-tuned on instructions | — |
| RWKV-5 (Eagle) | 2024 | One matrix per head as state, no sigmoid on the receptance, an additional gate, normalization per head, and a hidden width of `3.5D` in channel mixing; 0.46B to 7.5B parameters | — |
| RWKV-6 (Finch) | 2024 | Token shift and decay that depend on the input through small networks; 1.6B and 3.1B parameters | — |
| RWKV-7 (Goose) | 2025 | Generalized delta rule for the state matrix, values of the first layer mixed into all layers, simpler token shift and channel mixing (last model of the block) | — |

## Lineage

- **Predecessors:** [Attention Free Transformer](attention-free-transformer.md) (its average with
  learned weights per pair of positions becomes a fading average),
  [Linear Transformer](linear-transformer.md) (attention as a recurrence),
  [Transformer](transformer.md) (residual blocks with two parts).
- **Successors:** RWKV-5, RWKV-6 and RWKV-7.
- **Related:** [Mamba](mamba.md), [RetNet](retnet.md),
  [Gated Linear Attention](gated-linear-attention.md) and [Gated DeltaNet](gated-deltanet.md) are
  other linear recurrences for language models; the last two and RWKV-5 to RWKV-7 have the same kind
  of state.

## Strengths and weaknesses

### Strengths

- Linear time in the length of the text, and constant time and memory per generated token.
- Trains in parallel over time, up to 14B parameters.
- Close to Transformers of similar compute on zero-shot benchmarks; open code and weights.
- RWKV-7 can recognize all regular languages with a constant number of layers (proof in its paper).

### Weaknesses

- The state of RWKV-4 is a single vector per layer, so details of a long context get lost; it fails
  Path-X and is weaker than S4 on all tasks of the Long Range Arena.
- The decay of RWKV-4 is the same for every input; the later versions change this, but every version
  needs newly trained weights.
- Fast training needs custom kernels and carefully chosen initial values and learning rates per
  parameter.

## SiNND

```sinnd
import std.nn

layer TokenShift(x: [N, T, D], last: [N, D]) -> (previous: [N, T, D], next_last: [N, D]) {
    """The step before every step of `x`; `last` is the one before the first."""
    previous = Concat(Unsqueeze(last, axis=1), x, axis=1)[:, 0:T]
    next_last = x[:, T - 1]
}

layer Interpolate(a: [N, T, D], b: [N, T, D]) -> (y: [N, T, D]) {
    """`a` and `b` mixed with one learned weight per channel: `a + mix (b - a)`."""
    param mix: [D]
    y = a .+ mix .* (b .- a)
}

layer TimeMix(x: [N, T, D], last: [N, D], memory: [N, 3, D])
    -> (y: [N, T, D], next_last: [N, D], next_memory: [N, 3, D]) {
    """
    Time mixing of RWKV-4 (paper Eq. 11 to 17). Every channel averages all values up to now with
    the weights `exp(k)`, which fade by the factor `exp(-exp(time_decay))` per step; the current
    value has the extra weight `time_first`. `memory` holds the sum of the weighted values, the
    sum of the weights and the logarithm of the factor taken out of both, so that no `exp`
    overflows.
    """
    param time_decay: [D]
    param time_first: [D]
    (previous, next_last) = TokenShift(x, last)
    k = Linear(Interpolate(previous, x), out=D, use_bias=false)
    v = Linear(Interpolate(previous, x), out=D, use_bias=false)
    r = Linear(Interpolate(previous, x), out=D, use_bias=false)
    decay = -exp(time_decay)
    (values, weights, peak) = (memory[:, 0], memory[:, 1], memory[:, 2])
    average = scan (k_t, v_t) in (k, v), axis=1 {
        now = k_t .+ time_first
        top = max(peak, now)
        (old, new) = (exp(peak .- top), exp(now .- top))
        yield (old .* values .+ new .* v_t) ./ (old .* weights .+ new)
        top = max(peak .+ decay, k_t)
        (old, new) = (exp(peak .+ decay .- top), exp(k_t .- top))
        values = old .* values .+ new .* v_t
        weights = old .* weights .+ new
        peak = top
    }
    y = Linear(sigmoid(r) .* average, out=D, use_bias=false)
    next_memory = Stack(values, weights, peak, axis=1)
}

layer ChannelMix(x: [N, T, D], last: [N, D]; hidden: int)
    -> (y: [N, T, D], next_last: [N, D]) {
    """Channel mixing of RWKV-4 (paper Eq. 14, 15 and 18): a gated network with a squared ReLU."""
    (previous, next_last) = TokenShift(x, last)
    k = ReLU(Linear(Interpolate(previous, x), out=hidden, use_bias=false))
    r = sigmoid(Linear(Interpolate(previous, x), out=D, use_bias=false))
    y = r .* Linear(k .* k, out=D, use_bias=false)
}

layer Decoder(x: [N, T, D], lasts: [layers, N, 2, D], memories: [layers, N, 3, D]; layers: int,
              hidden: int)
    -> (y: [N, T, D], next_lasts: [layers, N, 2, D], next_memories: [layers, N, 3, D]) {
    """
    `layers` blocks of time and channel mixing, each after a layer norm, with the norms after the
    embedding and at the end. The state of a layer is the last input of both parts and `memory`.
    """
    x = LayerNorm(x)
    (l, m) = for i in 0:layers {
        (a, last_time, memory) = TimeMix(LayerNorm(x), lasts[i, :, 0], memories[i])
        x = x + a
        (b, last_channel) = ChannelMix(LayerNorm(x), lasts[i, :, 1]; hidden)
        x = x + b
        yield (Stack(last_time, last_channel, axis=1), memory)
    }
    y = LayerNorm(x)
    next_lasts = Stack(l..., axis=0)
    next_memories = Stack(m..., axis=0)
}

model RWKV(@dtype(:int64) ids: [N, T]; vocab: int = 50277, dim: int = 768, layers: int = 12,
           hidden: int = 3072) -> (logits: [N, T, vocab]) {
    """RWKV-4 169M. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    lasts = zeros([layers, N, 2, dim])
    memories = zeros([layers, N, 3, dim]) .+ const(((0.0,), (0.0,), (-1e30,)))
    (y, _, _) = Decoder(Gather(words, ids), lasts, memories; layers, hidden)
    logits = Linear(y, out=vocab, use_bias=false)
}

model RWKVGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 50277, dim: int = 768,
                   layers: int = 12, hidden: int = 3072, max_new: int = 128,
                   temperature: float = 1.0, top_p: float = 0.85) -> (output: [N, P + max_new]) {
    """
    Continues every prompt by `max_new` tokens. After the prompt every step reads only the last
    token; the state of a layer is five vectors, however long the text is. The next token is drawn
    from the most probable ones that reach a total probability of `top_p`.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, hidden)
    let head = Linear(; out=vocab, use_bias=false)
    lasts = zeros([layers, N, 2, dim])
    memories = zeros([layers, N, 3, dim]) .+ const(((0.0,), (0.0,), (-1e30,)))
    (y, lasts, memories) = decoder(Gather(words, prompt), lasts, memories)
    logits = head(y[:, P - 1])
    drawn = scan step in arange(max_new), axis=0 {
        (sorted, order) = TopK(Softmax(logits); k=vocab)
        kept = CumSum(sorted, axis=-1) - sorted .<= top_p
        noise = -log(-log(random_uniform_like(sorted, low=1.2e-38)))           # Gumbel noise
        choice = ArgMax(Where(kept, log(sorted) / temperature, -inf) + noise, axis=-1,
                        keepdims=true)
        token = GatherElements(order, choice, axis=-1)
        (h, lasts, memories) = decoder(Gather(words, token), lasts, memories)
        logits = head(h[:, 0])
        yield token[:, 0]
    }
    output = Concat(prompt, drawn', axis=1)
}

layer LowRank(x: [N, T, D]; rank: int, act: layer = Identity, use_bias: bool = true)
    -> (y: [N, T, D]) {
    """Two linear layers through `rank` channels, the second one with a bias."""
    y = Linear(act(Linear(x, out=rank, use_bias=false)); out=D, use_bias)
}

layer TimeMix7(x: [N, T, D], first: [N, T, D] = nothing; heads: int, rank: int,
               value_rank: int, gate_rank: int) -> (y: [N, T, D], v: [N, T, D]) {
    """
    Time mixing of RWKV-7. The state of a head is a matrix `S` that maps keys to values. Every step
    fades it with a decay `w` per channel, removes a part `a` of the value stored for the
    key and writes the new one: `S = S diag(w) - (S q) (a q)ᵀ + v kᵀ`, where `q` is a normalized
    key. The receptance `r` reads it. Decay, `a` and the output gate depend on the input. `first`
    are the values of the first layer, which all later layers mix into their own.
    """
    let W = D ÷ heads
    param key_scale: [D]
    param key_rate: [D]
    param bonus: [heads, W]
    param norm_scale: [D]
    param norm_bias: [D]
    (previous, _) = TokenShift(x, zeros([N, D]))
    r = Linear(Interpolate(x, previous), out=D, use_bias=false)
    w = LowRank(Interpolate(x, previous); rank, act=Tanh)
    w = exp(-sigmoid(w) * exp(-0.5))
    k = Linear(Interpolate(x, previous), out=D, use_bias=false)
    mixed = Interpolate(x, previous)
    v = Linear(mixed, out=D, use_bias=false)
    if !isnothing(first) {
        v = v .+ (first .- v) .* sigmoid(LowRank(mixed; rank=value_rank))
    }
    a = sigmoid(LowRank(Interpolate(x, previous); rank))
    gate = LowRank(Interpolate(x, previous); rank=gate_rank, act=Sigmoid, use_bias=false)
    q = L2Normalize(Rearrange(k .* key_scale, [N, T, (heads, W)], [N, T, heads, W]))
    k = k .* (1.0 + (a - 1.0) .* key_rate)

    heads_r = Rearrange(r, [N, T, (heads, W)], [N, T, heads, W])
    heads_w = Rearrange(w, [N, T, (heads, W)], [N, T, heads, W])
    heads_k = Rearrange(k, [N, T, (heads, W)], [N, T, heads, W])
    heads_v = Rearrange(v, [N, T, (heads, W)], [N, T, heads, W])
    heads_a = Rearrange(a, [N, T, (heads, W)], [N, T, heads, W])
    S = zeros([N, heads, W, W])
    out = scan (r_t, w_t, k_t, v_t, a_t, q_t) in (heads_r, heads_w, heads_k, heads_v, heads_a, q),
        axis=1 {
        stored = S * Unsqueeze(q_t, axis=3)
        S = S .* Unsqueeze(w_t, axis=2) .- stored * Unsqueeze(a_t .* q_t, axis=2)
        S = S .+ Unsqueeze(v_t, axis=3) * Unsqueeze(k_t, axis=2)
        yield Squeeze(S * Unsqueeze(r_t, axis=3), axis=3)
    }
    out = Rearrange(LayerNorm(out; eps=64e-5, affine=false), [N, T, heads, W], [N, T, (heads, W)])
    own = Sum(heads_r .* heads_k .* bonus, axes=3, keepdims=true) .* heads_v
    out = out .* norm_scale .+ norm_bias .+ Rearrange(own, [N, T, heads, W], [N, T, (heads, W)])
    y = Linear(out .* gate, out=D, use_bias=false)
}

layer ChannelMix7(x: [N, T, D]; hidden: int) -> (y: [N, T, D]) {
    """Channel mixing of RWKV-7: a network with a squared ReLU after the token shift."""
    (previous, _) = TokenShift(x, zeros([N, D]))
    k = ReLU(Linear(Interpolate(x, previous), out=hidden, use_bias=false))
    y = Linear(k .* k, out=D, use_bias=false)
}

model RWKV7(@dtype(:int64) ids: [N, T]; vocab: int = 65536, dim: int = 768, layers: int = 12,
            heads: int = 12, hidden: int = 3072, rank: int = 64, value_rank: int = 32,
            gate_rank: int = 128) -> (logits: [N, T, vocab]) {
    """RWKV-7 World 0.1B ("Goose"). `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    x = LayerNorm(Gather(words, ids))
    (y, first) = TimeMix7(LayerNorm(x); heads, rank, value_rank, gate_rank)
    x = x + y
    x = x + ChannelMix7(LayerNorm(x); hidden)
    for i in 1:layers {
        (y, _) = TimeMix7(LayerNorm(x), first; heads, rank, value_rank, gate_rank)
        x = x + y
        x = x + ChannelMix7(LayerNorm(x); hidden)
    }
    logits = Linear(LayerNorm(x), out=vocab, use_bias=false)
}
```

- **Fidelity:** faithful to the released RWKV-4 169M and RWKV-7 World 0.1B. `RWKVGenerate` generates
  with the recurrence of RWKV-4 and draws the tokens as `RWKV_in_150_lines.py` does; it has no end
  token. `RWKV7` starts from an empty state and does not return the last one. Left out: the training
  kernels and the versions 5 and 6.
- **Checked:** with the released weights the logits of RWKV-4 differ by at most 1.2e-4 (range -60 to
  11) from Hugging Face `transformers` for texts of 1 to 250 tokens, those of RWKV-7 by at most
  1.3e-4 (range -44 to 13) from a transcription of the official `rwkv_v7_numpy.py` for texts of 1 to
  120 tokens, both with the same most probable token everywhere. With `top_p` 0 `RWKVGenerate` gives
  the most probable tokens; with `top_p` 0.5 and temperature 0.7 it draws only allowed tokens with
  the expected frequencies (400 samples).
- **Sampling:** the official function removes all tokens below the probability at which the sum
  passes `top_p`, so it differs from the block only when several tokens have exactly that
  probability.
- **Parameters:** 169,342,464 for RWKV-4 169M, as in the checkpoint: embedding and output head 38.6M
  each, 12 blocks of 7,676,160, and two layer norms. 191,034,624 for RWKV-7 World 0.1B, as in the
  checkpoint.
- **Std ops:** `Concat`, `Unsqueeze`, `Linear`, `exp`, `max`, `sigmoid`, `Stack`, `ReLU`,
  `LayerNorm`, `zeros`, `const`, `Gather`, `arange`, `TopK`, `Softmax`, `CumSum`, `log`,
  `random_uniform_like`, `ArgMax`, `Where`, `GatherElements`, `Identity`, `Tanh`, `Sigmoid`,
  `L2Normalize`, `Rearrange`, `Squeeze`, `Sum`.
- **Local layers:** `TokenShift`, `Interpolate`, `TimeMix`, `ChannelMix` and `Decoder` for RWKV-4;
  `LowRank`, `TimeMix7` and `ChannelMix7` for RWKV-7.
- **ONNX:** all three models export with `sinnd-onnx`: `RWKV` has 862 nodes and 12 `Scan` loops
  (1,150 nodes with the loop bodies), `RWKVGenerate` 871 (2,269) and `RWKV7` 1,263 (1,456).

## References

- **Paper:** Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, et al., "RWKV:
  Reinventing RNNs for the Transformer Era", Findings of EMNLP 2023.
  <https://arxiv.org/abs/2305.13048>
- **Code:** <https://github.com/BlinkDL/RWKV-LM> (Apache-2.0)
- **Reference implementation:** Hugging Face `transformers` (`RwkvForCausalLM`); released weights
  <https://huggingface.co/RWKV/rwkv-4-169m-pile> and <https://huggingface.co/BlinkDL/rwkv-7-world>
- **Further reading:** Bo Peng, Daniel Goldstein, Quentin Anthony, Alon Albalak, Eric Alcaide, et
  al., "Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence", 2024.
  <https://arxiv.org/abs/2404.05892>; Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide,
  Xingjian Du, et al., "RWKV-7 "Goose" with Expressive Dynamic State Evolution", 2025.
  <https://arxiv.org/abs/2503.14456>
