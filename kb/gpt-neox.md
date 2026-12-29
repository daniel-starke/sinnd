---
name: GPT-NeoX
aliases: [GPT-NeoX-20B, GPT-J, Pythia]
authors: [Sid Black, Stella Biderman, Eric Hallahan, Quentin Anthony, Leo Gao, et al.]
organization: [EleutherAI]
published: 2021-06-04
field: language
tags: [transformer, decoder-only, self-attention, rotary, parallel-attention, autoregressive, pre-training, open-weights]
parameters:
  GPT-J-6B: 6.05B
  GPT-NeoX-20B: 20.6B
  Pythia-70M: 70M
  Pythia-160M: 162M
  Pythia-12B: 12B
license: Apache-2.0
sinnd: faithful
---

# GPT-NeoX

The open language models of EleutherAI: GPT-J-6B, GPT-NeoX-20B and the Pythia models, all trained on
the public data set The Pile. They are decoders like [GPT-3](gpt.md) with two changes that later
models took over, rotary position embeddings and a block that computes attention and feed-forward
network side by side.

## Purpose and applications

The weights of [GPT-3](gpt.md) were never published. EleutherAI trained similar models and released
weights and code, so that others can study and build on them: GPT-J-6B in June 2021 and GPT-NeoX-20B
in 2022, by the knowledge of its authors the largest dense autoregressive model with public weights
at that time.

Pythia serves research on how models learn: eight sizes from 70M to 12B parameters, each trained
once on The Pile and once on a deduplicated version of it. All models see the same data in the same
order, and 154 checkpoints of every training are public.

## Key innovations

- **Attention and feed-forward network side by side**: both read the block input and are added to it
  in one sum. In a model that is split over several devices every residual sum costs a reduction
  over all of them, and this block needs only one. The authors measured 15% more throughput, with
  similar loss curves early in training (§2.1.2). The block was introduced by GPT-J.
- **Rotary positions on a part of the channels**: the rotation covers a quarter of the channels of
  every query and key head and leaves the others unchanged; early experiments found this the best
  balance of quality and cost (§2.1.1). Rotary embeddings themselves are from RoFormer.
- **Fully open training**: data, code, weights and, for Pythia, the checkpoints of the training.

## Architecture

GPT-NeoX-20B has 44 blocks of width 6144 with 64 heads. A block computes
`x + attention(norm1(x)) + mlp(norm2(x))`; the two normalizations were meant to be one, as in GPT-J,
but an oversight in the code was noticed too late to restart, and small experiments showed no
difference in quality. Queries and keys are rotated by angles proportional to the position in the
first 24 of the 96 channels of each head. All attention layers are dense, there is no position
table, and the output layer is a matrix of its own.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 6144]` |
| Block x44 | first normalization, causal attention with rotary positions, 64 heads of width 96 | `[N, T, 6144]` |
| | second normalization, 6144 → 24576 → 6144 with GELU | `[N, T, 6144]` |
| | sum of block input, attention and feed-forward network | `[N, T, 6144]` |
| Output | normalization, linear layer without bias | `[N, T, 50432]` |

GPT-J-6B has 28 blocks of width 4096 with 16 heads and rotates 64 of the 256 channels of each head.
It uses one normalization per block and has no biases in the attention, but one in the output layer.
It also pairs neighboring channels for the rotation, while GPT-NeoX pairs the first half of the
rotated channels with the second.

## Features

- Context of 2,048 tokens; no table limits the length, but the models have not been trained on
  longer texts.
- GPT-J uses the tokenizer of GPT-2. GPT-NeoX-20B and Pythia have one of the same size trained on
  The Pile, with tokens for runs of spaces that shorten program code.
- The embedding tables have more rows (50,400 and 50,432) than the 50,257 tokens.
- Weights of all models are public under the Apache 2.0 license, with the training code.

## Compute and data

- **Training data:** The Pile, 825 GiB of mostly English text from 22 sources. Pythia: 300 billion
  tokens per model, about 1.5 epochs of the deduplicated version.
- **Training cost:** GPT-J-6B: 402 billion tokens on a TPU v3-256, 1.5e22 FLOPs. GPT-NeoX-20B:
  150,000 steps with 3.15 million tokens each on 96 A100 GPUs with 40 GB, 1,830 hours and 43.92 MWh.
- **Results** without examples (GPT-J-6B and GPT-NeoX-20B in the same evaluation): LAMBADA 68.3% and
  72.0%, HellaSwag 51.8% and 53.5%, PIQA 75.2% and 77.9%, TriviaQA 17.0% and 25.9%. The largest
  GPT-3 of the OpenAI API reaches 75.2%, 59.2%, 79.1% and 40.9%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GPT-J-6B | 2021 | 28 blocks of width 4096, one normalization per block, no attention biases | — |
| Pythia | 2023 | 70M to 12B parameters, exact GELU, checkpoints of the whole training | — |
| PaLM | 2022 | One normalization without shift, SwiGLU, one key and value head, no biases | [PaLM](palm.md) |
| Falcon | 2023 | Key and value heads shared by many query heads, no biases | [Falcon](falcon.md) |
| Phi-1, Phi-1.5, Phi-2 | 2023 | One normalization per block, trained on selected and generated data | [Phi](phi.md) |

## Lineage

- **Predecessors:** [GPT-3](gpt.md) (size, training settings), RoFormer (rotary positions),
  Megatron-LM and DeepSpeed (code base), GPT-Neo (earlier models of EleutherAI).
- **Successors:** Pythia, [PaLM](palm.md), [Falcon](falcon.md) and [Phi](phi.md) (parallel block),
  [LLaMA](llama.md) (rotary positions).

## Strengths and weaknesses

### Strengths

- Everything needed to repeat the training is public, which makes Pythia a common object of studies.
- The parallel block needs one reduction per layer instead of two when it is split over devices.
- Rotary positions need no parameters.
- GPT-NeoX-20B gains much more from examples in its input than models of similar size (§5.2).

### Weaknesses

- Below the largest GPT-3 on most language tasks.
- Every head has its own keys and values, so the cache for generation is large; later models share
  them.
- 2,048 tokens of context.
- The Pile is mostly English, so other languages are weak.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                interleaved: bool, use_bias: bool) -> (y: [N, T, D]) {
    """
    Causal self-attention; only the first `2R` channels of every query and key head are rotated.
    GPT-J pairs neighboring channels (`interleaved`), GPT-NeoX the two halves.
    """
    q = Linear(x; out=D, use_bias)
    k = Linear(x; out=D, use_bias)
    v = Linear(x; out=D, use_bias)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads, interleaved, dim=2R)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads, interleaved, dim=2R)
    y = Linear(ScaledDotProductAttention(q, k, v; heads, causal=true); out=D, use_bias)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                   hidden: int, act: layer, shared_norm: bool, interleaved: bool, use_bias: bool)
    -> (y: [N, T, D]) {
    """
    Attention and feed-forward network side by side, added to the input in one sum. GPT-J
    normalizes the input once for both (`shared_norm`), GPT-NeoX once for each.
    """
    h = LayerNorm(x; eps=1e-5)
    if shared_norm {
        g = h
    } else {
        g = LayerNorm(x; eps=1e-5)
    }
    y = x + Attention(h, cos_cache, sin_cache; heads, interleaved, use_bias) + MLP(g; hidden, act)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, hidden: int, rotary: int, act: layer,
              shared_norm: bool = false, interleaved: bool = false, use_bias: bool = true)
    -> (y: [N, T, D]) {
    """`layers` blocks with the same rotary angles and the final normalization."""
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=rotary)
    for i in 0:layers {
        x = DecoderBlock(x, cos_cache, sin_cache; heads, hidden, act, shared_norm, interleaved,
                         use_bias)
    }
    y = LayerNorm(x; eps=1e-5)
}

model GPTNeoX(@dtype(:int64) ids: [N, T]; vocab: int = 50432, dim: int = 6144, layers: int = 44,
              heads: int = 64, hidden: int = 24576, rotary: int = 24,
              act: layer = GELU(; approximate=:tanh)) -> (logits: [N, T, vocab]) {
    """
    GPT-NeoX-20B; the Pythia models use the exact `GELU`. `logits[:, t]` scores the token after
    `ids[:, t]`.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, hidden, rotary, act)
    logits = Linear(y; out=vocab, use_bias=false)
}

model GPTJ(@dtype(:int64) ids: [N, T]; vocab: int = 50400, dim: int = 4096, layers: int = 28,
           heads: int = 16, hidden: int = 16384, rotary: int = 64) -> (logits: [N, T, vocab]) {
    """
    GPT-J-6B: one normalization per block, no biases in the attention, one in the output layer.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, hidden, rotary, act=GELU(; approximate=:tanh),
                shared_norm=true, interleaved=true, use_bias=false)
    logits = Linear(y; out=vocab)
}

model GPTNeoXGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 50432, dim: int = 6144,
                      layers: int = 44, heads: int = 64, hidden: int = 24576, rotary: int = 24,
                      act: layer = GELU(; approximate=:tanh), max_new: int = 128, eos: int = 0)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|endoftext|> or by `max_new` tokens.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden, rotary, act)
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

- **Fidelity:** faithful: GPT-NeoX-20B with 20,554,567,680 parameters, the number of its model card
  and of the released files without the stored masks and frequencies. The Pythia models set the
  sizes and `act=GELU`. GPT-J-6B has 6,050,882,784 parameters; the number of its model card,
  6,053,381,344, is 2,498,560 higher than its configuration gives. `GPTNeoXGenerate` reads the whole
  text again in every step instead of keeping keys and values, which gives the same result. Left
  out: sampling and the tokenizer.
- **Std ops:** `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `LayerNorm`, `MLP`,
  `Expand`, `arange`, `RotaryCache`, `GELU`, `Gather`, `Concat`, `full`, `All`, `Where`, `ArgMax`,
  `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `Decoder`.
- **ONNX:** all models export with `sinnd-onnx` (901, 442 and 23 nodes; the generation is a `Loop`).
  The weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. With
  the released weights of Pythia-160M the logits agree with `transformers` within 0.04 on values up
  to 842 for texts of up to 40 tokens, and 16 continuations of 16 tokens are equal. For small models
  with random weights, one in the form of GPT-NeoX-20B and one in that of GPT-J, the difference is
  below 1e-5.

## References

- **Paper:** Sid Black, Stella Biderman, Eric Hallahan, Quentin Anthony, Leo Gao, et al.,
  "GPT-NeoX-20B: An Open-Source Autoregressive Language Model", ACL Workshop on Challenges &
  Perspectives in Creating Large Language Models, 2022. <https://arxiv.org/abs/2204.06745>
- **Code:** <https://github.com/EleutherAI/gpt-neox>, GPT-J:
  <https://github.com/kingoflolz/mesh-transformer-jax>
- **Reference implementation:** `GPTNeoXForCausalLM` and `GPTJForCausalLM` in Hugging Face
  `transformers` with the released weights <https://huggingface.co/EleutherAI/gpt-neox-20b> and
  <https://huggingface.co/EleutherAI/gpt-j-6b>
- **Further reading:** Stella Biderman et al., "Pythia: A Suite for Analyzing Large Language Models
  Across Training and Scaling", 2023 <https://arxiv.org/abs/2304.01373>; Jianlin Su et al.,
  "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021
  <https://arxiv.org/abs/2104.09864>
