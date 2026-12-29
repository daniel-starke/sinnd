---
name: Arcee Trinity
aliases: [Trinity Large, Trinity Mini, Trinity Nano, AFMoE]
authors: [Varun Singh, Lucas Krauss, Sami Jaghouar, Matej Sirovatka, Charles Goddard, et al.]
organization: [Arcee AI, Prime Intellect, DatologyAI]
published: 2025-12-01
field: language
tags: [transformer, decoder-only, autoregressive, mixture-of-experts, moe, shared-expert, load-balancing, sliding-window-attention, no-positional-encoding, gated-attention, grouped-query-attention, qk-norm, rmsnorm, swiglu, rotary, muon, open-weights]
parameters:
  Trinity Nano: 6.12B / 1B
  Trinity Mini: 26.1B / 3B
  Trinity Large: 399B / 13B
license: OpenMDW-1.1
sinnd: faithful
---

# Arcee Trinity

A family of open sparse language models. Trinity Large has 399 billion parameters, of which only 13
billion compute for each token: 4 of 256 experts. Three of four layers see a window of recent
tokens, and the fourth sees the whole text without any position information.

## Purpose and applications

The authors want open models that companies can run and adapt themselves, with little computation
for long inputs and outputs. The two small models came first and tested data, structure and training
for the large one.

Uses are assistants, programs that call tools and code. Trinity Large is published in several states
of its training, which makes it interesting for research: after 10 trillion tokens, at the end of
the pre-training, and after short and longer post-training.

## Key innovations

- **Balance with small steps** (SMEBU, Trinity Large): as in [DeepSeek-V3](deepseek-v3.md), a bias
  per expert steers the choice. Its correction is not a fixed step but follows the size of the
  overload, limited by `tanh` and smoothed over time, so that it can come to rest.
- **Mixed documents in each batch**: a buffer holds thousands of documents, and every training
  sequence is filled with pieces of random ones. In a small experiment this reduced the imbalance
  between parts of a batch by 46%.

The structure combines published parts: gated attention, a window in three of four layers and global
layers without positions.

## Architecture

A block adds attention and a network to the residual stream, each normalized before and after. The
reference variant is Trinity Large.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table times √3072 | `[N, T, 3072]` |
| Attention in block x60 | 48 query heads and 8 key and value heads of width 128, QK-norm; three layers with rotary positions and a window of 4,096 tokens, then one without both | `[N, T, 3072]` |
| Network in the first 6 blocks | SwiGLU network 3072 → 12288 → 3072 | `[N, T, 3072]` |
| Network in the other 54 blocks | shared expert plus 4 of 256 experts 3072 → 3072 → 3072 | `[N, T, 3072]` |
| Output | RMSNorm, linear layer | `[N, T, 200192]` |

A second projection of the input with a sigmoid scales every channel of the attention output before
the last projection. The sigmoid scores of the router plus the balancing biases pick the experts;
the scores without bias are rescaled to the sum 2.448. The scales of the normalizations behind
attention and network start at `1/√60`.

| | Nano | Mini | Large |
|---|:--:|:--:|:--:|
| Blocks, dense ones | 56, 2 | 32, 2 | 60, 6 |
| Width | 1,024 | 2,048 | 3,072 |
| Query / key and value heads | 8 / 2 | 32 / 4 | 48 / 8 |
| Window | 2,048 | 2,048 | 4,096 |
| SwiGLU width | 3,072 | 6,144 | 12,288 |
| Experts, active, width | 128, 8, 256 | 128, 8, 1,024 | 256, 4, 3,072 |
| Sum of the gates | 2.826 | 2.826 | 2.448 |

## Features

- Context of 128,000 tokens for Nano and Mini and 512,000 for Large, which was extended with texts
  of 256,000 tokens. Pre-training used 4,096 and 8,192.
- Extending the context only trains the global layers for longer texts; the windows stay.
- Own vocabulary of 200,000 tokens, which encodes numbers in groups of three digits.
- Weights for commercial use under the OpenMDW license.

## Compute and data

- **Training data:** selected by DatologyAI. Nano and Mini: 10 trillion tokens. Large: 17 trillion
  tokens, drawn from a set of 20 trillion; more than 8 trillion tokens of web text, code and science
  were written by models.
- **Training cost:** Nano and Mini on 512 H200, Large on 2,048 B300 GPUs; the time is not in the
  report. All were trained with Muon.
- **Results:** Trinity Large Base: MMLU 82.6%, MMLU-Pro 66.0%, GPQA Diamond 43.9%, MATH500 65.2%.
  Trinity Large Preview (chat): MMLU 87.2%, MMLU-Pro 75.3%, GPQA Diamond 63.3%, AIME 2025 24.4%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Trinity Nano, Trinity Mini | 2025 | Smaller, more experts per token, simple balancing steps | — |
| Trinity Large TrueBase | 2026 | State after 10 trillion tokens, before the learning rate falls | — |
| Trinity Large Preview | 2026 | Light post-training for chats and tools | — |
| Trinity Large Thinking | 2026 | Trained to reason before the answer | — |
| GLM-4.5 | 2025 | 160 experts and 8 active ones, all layers global | [GLM-4.5](glm-4-5.md) |
| Olmo 3 | 2025 | The same layer pattern without experts; all layers have positions | [OLMo](olmo.md) |

## Lineage

- **Predecessors:** [DeepSeek-V3](deepseek-v3.md) (shared expert, sigmoid scores, balancing biases),
  [Gemma](gemma.md) (window in most layers, normalized outputs), gated attention (Qiu et al., 2025).
- **Successors:** none so far.

## Strengths and weaknesses

### Strengths

- Little computation for its quality: the authors see Trinity Large Base close to GLM-4.5 Base with
  about 2.5 times fewer active parameters.
- Long texts are cheap in three of four layers, and the context could be extended with little extra
  training: 0.976 in a search test with 512,000 tokens.
- Detailed report about failed runs and their repair; several training states are published.

### Weaknesses

- All 399 billion parameters must be stored, about 800 GB with 16 bits.
- Trinity Large Preview had little post-training, as the authors write; AIME 2025 is weak.
- Six changes that stabilized the training were made at once, so that the effect of each is unknown.
- The training data are not published.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int, kv_heads: int,
                head_dim: int, eps: float, window: int = nothing) -> (y: [N, T, D]) {
    """
    Causal grouped-query attention with normalized queries and keys (paper §2.2). Local layers
    rotate them by their position and see the last `window` tokens; global layers have no window
    and no positions. A sigmoid gate, computed from the input, scales every output channel.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    q = Rearrange(q, [N, T, (heads, head_dim)], [N, T, heads, head_dim])
    k = Rearrange(k, [N, T, (kv_heads, head_dim)], [N, T, kv_heads, head_dim])
    q = Rearrange(RMSNorm(q; eps), [N, T, heads, head_dim], [N, T, (heads, head_dim)])
    k = Rearrange(RMSNorm(k; eps), [N, T, kv_heads, head_dim], [N, T, (kv_heads, head_dim)])
    if !isnothing(window) {
        q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
        k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    }
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true, window)
    gate = sigmoid(Linear(x; out=heads * head_dim, use_bias=false))
    y = Linear(a .* gate; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; attention: layer,
                   network: layer, eps: float) -> (y: [N, T, D]) {
    """Attention, then `network`; inputs and outputs of both are RMS-normalized (paper §2.4)."""
    h = x + RMSNorm(attention(RMSNorm(x; eps), cos_cache, sin_cache); eps)
    y = h + RMSNorm(network(RMSNorm(h; eps)); eps)
}

layer SparseNetwork(x: [N, T, D]; hidden: int, experts: int, active: int, scaling: float)
    -> (y: [N, T, D]) {
    """
    One shared expert sees every token, and `active` of the routed experts are added with sigmoid
    gates that are rescaled to the sum `scaling`. A bias per expert, which training adjusts to
    balance the load, only enters the choice (paper §2.3).
    """
    y = MixtureOfExperts(x; experts, k=active, expert=GatedMLP(; hidden), gate=:sigmoid, scaling,
                         selection_bias=true, shared=GatedMLP(; hidden))
}

layer Decoder(x: [N, T, D]; layers: int, dense: int, heads: int, kv_heads: int, head_dim: int,
              window: int, hidden: int, moe_hidden: int, experts: int, active: int, scaling: float,
              eps: float) -> (y: [N, T, D]) {
    """
    Blocks over the token embeddings, which are scaled by `√D`, and the final normalization. Every
    fourth layer is global. The first `dense` blocks have a SwiGLU network, the others the mixture
    of experts.
    """
    h = x * sqrt(D)
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim)
    for i in 0:layers {
        let reach = ifelse(i % 4 == 3, nothing, window)
        if i < dense {
            h = DecoderBlock(h, cos_cache, sin_cache; eps, network=GatedMLP(; hidden),
                             attention=Attention(; heads, kv_heads, head_dim, eps, window=reach))
        } else {
            h = DecoderBlock(h, cos_cache, sin_cache; eps,
                             network=SparseNetwork(; hidden=moe_hidden, experts, active, scaling),
                             attention=Attention(; heads, kv_heads, head_dim, eps, window=reach))
        }
    }
    y = RMSNorm(h; eps)
}

model Trinity(@dtype(:int64) ids: [N, T]; vocab: int = 200192, dim: int = 3072, layers: int = 60,
              dense: int = 6, heads: int = 48, kv_heads: int = 8, head_dim: int = 128,
              window: int = 4096, hidden: int = 12288, moe_hidden: int = 3072, experts: int = 256,
              active: int = 4, scaling: float = 2.448, eps: float = 1e-5)
    -> (logits: [N, T, vocab]) {
    """Trinity Large. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, dense, heads, kv_heads, head_dim, window, hidden,
                moe_hidden, experts, active, scaling, eps)
    logits = Linear(y; out=vocab, use_bias=false)
}

model TrinityGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 200192, dim: int = 3072,
                      layers: int = 60, dense: int = 6, heads: int = 48, kv_heads: int = 8,
                      head_dim: int = 128, window: int = 4096, hidden: int = 12288,
                      moe_hidden: int = 3072, experts: int = 256, active: int = 4,
                      scaling: float = 2.448, eps: float = 1e-5, max_new: int = 128, eos: int = 3)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|im_end|> or by `max_new` tokens.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, dense, heads, kv_heads, head_dim, window, hidden, moe_hidden,
                          experts, active, scaling, eps)
    let head = Linear(; out=vocab, use_bias=false)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = Where(ended, eos, ArgMax(head(y); axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: Trinity Large with 398,635,272,192 parameters as in the released
  checkpoint, without the 13,824 balancing biases, which are states. Nano and Mini set the values of
  the table and have 6,119,996,416 and 26,123,970,560 parameters. `TrinityGenerate` reads the whole
  text again in every step instead of keeping keys and values, which gives the same result. Left
  out: sampling and the tokenizer.
- **Std ops:** `Linear`, `Rearrange`, `RMSNorm`, `RotaryEmbedding`, `ScaledDotProductAttention`,
  `sigmoid`, `MixtureOfExperts`, `GatedMLP`, `sqrt`, `Expand`, `arange`, `RotaryCache`, `Gather`,
  `Concat`, `full`, `All`, `Where`, `ArgMax`, `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no gate, window and rotary positions),
  `DecoderBlock`, `SparseNetwork`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (128,518 and 24 nodes; the generation is a `Loop`).
  All experts compute all tokens and the unused outputs are multiplied by zero, so that the export
  saves no computation. The weights exceed the 2 GiB of a protobuf file: use `--external-data` or
  `--weights inputs`. The model is too large for a test with released weights. A small model with
  nine blocks, seven experts, a window of 6 and random weights agrees with `transformers` within
  4e-6 on values up to 8 for texts of up to 40 tokens, and 16 generated texts are equal.

## References

- **Paper:** Varun Singh, Lucas Krauss, Sami Jaghouar, Matej Sirovatka, Charles Goddard, et al.,
  "Arcee Trinity Large Technical Report", 2026. <https://arxiv.org/abs/2602.17004>
- **Announcements:** Trinity Mini and Nano, 2025 <https://www.arcee.ai/blog/the-trinity-manifesto>;
  Trinity Large, 2026 <https://www.arcee.ai/blog/trinity-large>
- **Code:** <https://github.com/arcee-ai/trinity-large-tech-report> (report; the training code is
  not published)
- **Reference implementation:** `AfmoeForCausalLM` in Hugging Face `transformers` with the released
  weights <https://huggingface.co/arcee-ai/Trinity-Large-Base>,
  <https://huggingface.co/arcee-ai/Trinity-Mini-Base> and
  <https://huggingface.co/arcee-ai/Trinity-Nano-Base>
- **Further reading:** Zihan Qiu et al., "Gated Attention for Large Language Models: Non-linearity,
  Sparsity, and Attention-Sink-Free", 2025 <https://arxiv.org/abs/2505.06708>
