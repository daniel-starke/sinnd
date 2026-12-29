---
name: LLaDA
aliases: [Large Language Diffusion with mAsking, LLaDA 8B]
authors: [Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, et al.]
organization: [Renmin University of China, Ant Group]
published: 2025-02-14
venue: NeurIPS 2025
field: language
tags: [diffusion, masked-diffusion, transformer, bidirectional, non-autoregressive, rmsnorm, swiglu, rotary, open-weights]
parameters:
  LLaDA 1B: 1.49B
  LLaDA 8B: 8.02B
license: MIT
sinnd: faithful
---

# LLaDA

A language model with 8 billion parameters that does not write from left to right. It starts with an
answer of masks, predicts all of them at once and keeps the most certain tokens, step by step. It
showed that this kind of diffusion can reach the level of Llama 3 8B in many tests.

## Purpose and applications

The authors ask whether the abilities of large language models depend on predicting the next token.
LLaDA is a counterexample: a diffusion model trained from the beginning on 2.3 trillion tokens that
follows instructions and learns from examples in the prompt.

It is mainly used in research on language models with diffusion, for example for faster generation,
training on preferences and models that read images.

## Key innovations

- **Masked diffusion at the size of a large language model**: in training, each text gets a random
  share of masks between 0 and 100%, and the model restores them. With the loss divided by this
  share, the objective bounds the probability of the text, unlike that of [BERT](bert.md) with its
  fixed share.
- **Same treatment of both directions**: asked for the previous instead of the next line of a
  Chinese poem, LLaDA 8B Instruct falls from 51.8% to 45.6%, GPT-4o from 82.7% to 34.3%.

## Architecture

The mask predictor is the Transformer of [LLaMA](llama.md) without the causal mask. It has as many
key and value heads as query heads, since a cache cannot be used, and a narrower network in return.

| Stage | Operation | Output shape |
|---|---|---|
| Input | tokens and masks | `[N, T]` |
| Embedding | token table | `[N, T, 4096]` |
| Block x32 | RMSNorm, attention to all tokens with 32 heads and rotary positions, residual sum | `[N, T, 4096]` |
| | RMSNorm, SwiGLU network 4096 → 12288 → 4096, residual sum | `[N, T, 4096]` |
| Output | RMSNorm, linear layer | `[N, T, 126464]` |
| Generation | answer of masks; in each step predict all, keep the most certain ones | `[N, P + new]` |

With `L` tokens and `S` steps, `L / S` tokens become final in each step. The certainty of a token is
its probability (*low-confidence remasking*). The published program has these options:

- **Blocks**: the answer is filled block by block from left to right, all blocks behind being masks.
  This works better for the chat model in mathematics: 78.6% instead of 69.4% in GSM8K.
- **Guidance**: a second pass without the prompt; the difference is amplified.
- **Temperature**: random numbers are added to the scores before the choice.

## Features

- Length of the answer and number of steps are chosen before the generation; what follows an end
  token is discarded.
- Fewer steps make the generation faster and worse.
- Trained with sequences of 4,096 tokens.
- Published as base model and as chat model.

## Compute and data

- **Training data:** 2.3 trillion tokens of web text, code, mathematics and several languages; 4.5
  million pairs for the chat model.
- **Training cost:** 0.13 million H800 hours.
- **Results:** base model, in brackets Llama 3 8B in the same evaluation: MMLU 65.9% (65.4%), GSM8K
  70.3% (48.7%), HumanEval 35.4% (34.8%), HellaSwag 70.5% (79.1%), BBH 49.7% (62.1%).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LLaDA-V | 2025 | Reads images | — |
| LLaDA 1.5 | 2025 | Trained on human preferences with less noise in the gradient: GSM8K +4.7 points | — |
| LLaDA-MoE | 2025 | Mixture of experts, 7 billion parameters, 1.4 billion active, 20 trillion tokens | — |
| LLaDA2.0 | 2025 | 16 and 100 billion parameters, made from autoregressive models | — |
| iLLaDA | 2026 | 12 trillion tokens, grouped-query attention, tied token table | — |
| BD3-LM | 2025 | Blocks one after the other with a cache, diffusion within each | — |
| DiffusionGemma | 2026 | Gemma 4 26B-A4B trained further, blocks of 256 tokens | [Gemma 4](gemma-4.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) (restoring masked tokens), [MaskGIT](maskgit.md) (keeping the
  most certain tokens), [LLaMA](llama.md) (block), masked diffusion models for text with fewer
  parameters.
- **Successors:** LLaDA-MoE, LLaDA2.0, iLLaDA.

## Strengths and weaknesses

### Strengths

- Several tokens per step: at the quality of Llama 3 8B it was 1.5 times faster in GSM8K and 1.8
  times in MATH in the authors' test.
- Can use the text on both sides of a gap.
- Simple training, close to that of other language models.

### Weaknesses

- Every step computes the whole text. With one step per token this costs much more than an
  autoregressive model with a cache.
- The length of the answer must be known in advance.
- Weaker than Llama 3 8B in several tests of common sense, although trained on 2.3 instead of 15
  trillion tokens.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int)
    -> (y: [N, T, D]) {
    """
    Self-attention with rotary positions and without a causal mask: every token sees all others.
    """
    q = RotaryEmbedding(Linear(x; out=D, use_bias=false), cos_cache, sin_cache; heads)
    k = RotaryEmbedding(Linear(x; out=D, use_bias=false), cos_cache, sin_cache; heads)
    v = Linear(x; out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v; heads); out=D, use_bias=false)
}

layer Block(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int, hidden: int,
            eps: float) -> (y: [N, T, D]) {
    """Attention, then the SwiGLU network; each reads the RMS-normalized residual stream."""
    h = x + Attention(RMSNorm(x; eps), cos_cache, sin_cache; heads)
    y = h + GatedMLP(RMSNorm(h; eps); hidden)
}

layer MaskPredictor(@dtype(:int64) ids: [N, T]; vocab: int, dim: int, layers: int, heads: int,
                    hidden: int, eps: float, theta: float) -> (logits: [N, T, vocab]) {
    """Scores the tokens for every position of a partly masked text, all at the same time."""
    param words: [vocab, dim]
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=dim / heads, theta)
    x = Gather(words, ids)
    for i in 0:layers {
        x = Block(x, cos_cache, sin_cache; heads, hidden, eps)
    }
    logits = Linear(RMSNorm(x; eps); out=vocab, use_bias=false)
}

model LLaDA(@dtype(:int64) ids: [N, T]; vocab: int = 126464, dim: int = 4096, layers: int = 32,
            heads: int = 32, hidden: int = 12288, eps: float = 1e-5, theta: float = 500000.0)
    -> (logits: [N, T, vocab]) {
    """
    LLaDA 8B. `logits[:, t]` scores the token at position `t` itself. Only the scores of masked
    positions (token 126336) are of use.
    """
    logits = MaskPredictor(ids; vocab, dim, layers, heads, hidden, eps, theta)
}

model LLaDAGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 126464, dim: int = 4096,
                    layers: int = 32, heads: int = 32, hidden: int = 12288, eps: float = 1e-5,
                    theta: float = 500000.0, new: int = 128, steps: int = 128, block: int = 128,
                    temperature: float = 0.0, guidance: float = 0.0, mask: int = 126336)
    -> (output: [N, P + new]) {
    """
    Answers every prompt with `new` tokens, which start as masks (`generate.py`). Each of the
    `steps` steps predicts all masked tokens, keeps those with the highest probability and masks
    the others again (low-confidence remasking). With a `block` shorter than the answer the blocks
    are filled from left to right. `guidance` scales the guidance by a pass without the prompt.
    """
    assert new % block == 0 && steps % (new ÷ block) == 0, "every block needs the same steps"
    let predictor = MaskPredictor(; vocab, dim, layers, heads, hidden, eps, theta)
    let rounds = steps ÷ (new ÷ block)                       # steps for every block
    tokens = Concat(prompt, Expand(arange(mask + 1, start=mask), [N, new]); axis=1)
    given = Concat(full([N, P], true), full([N, new], false); axis=1) .& (tokens .!= mask)
    step = arange(1)
    while step[0] .< steps, max=steps {
        logits = predictor(tokens)
        if guidance > 0.0 {
            free = predictor(Where(given, mask, tokens))
            logits = free + (guidance + 1.0) * (logits - free)
        }
        if temperature > 0.0 {
            noise = -log(-log(random_uniform_like(logits, low=1.2e-38)))         # Gumbel noise
            choice = ArgMax(logits + temperature * noise; axis=-1, keepdims=true)
        } else {
            choice = ArgMax(logits; axis=-1, keepdims=true)
        }
        p = Squeeze(GatherElements(Softmax(logits; axis=-1), choice; axis=-1), axis=-1)
        # candidates are the masked tokens of the current block; `rank` 0 is the most probable one
        limit = P + (FloorDiv(step, rounds) + 1) * block
        open = (tokens .== mask) .& (arange(P + new) .< limit)
        rank = ArgSort(ArgSort(Where(open, p, -1.0); descending=true))
        count = block ÷ rounds + Where(Mod(step, rounds) .< block % rounds, 1, 0)
        tokens = Where(open .& (rank .< count), Squeeze(choice, axis=-1), tokens)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: LLaDA 8B with 8,015,581,184 parameters as in the released checkpoints.
  `LLaDAGenerate` is the published `generate` with low-confidence remasking, blocks, guidance and
  temperature. Left out: random remasking, the options that suppress end tokens or favor the end of
  a reasoning part, padding, and the tokenizer.
- **Std ops:** `RotaryEmbedding`, `Linear`, `ScaledDotProductAttention`, `RMSNorm`, `GatedMLP`,
  `Expand`, `arange`, `RotaryCache`, `Gather`, `Concat`, `full`, `Where`, `log`,
  `random_uniform_like`, `ArgMax`, `Squeeze`, `GatherElements`, `Softmax`, `FloorDiv`, `ArgSort`,
  `Mod`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `Block`,
  `MaskPredictor`.
- **ONNX:** both models export with `sinnd-onnx` (565 and 27 nodes; the generation is a `Loop`). The
  weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. The
  released weights were not run. With random weights a small model agrees with the Llama of
  `transformers` without causal mask within 3e-5 on values up to 8. The generated texts are equal to
  those of a transcription of the official program for five settings, among them blocks, uneven
  steps, guidance and, with equal random numbers, temperature. The official program computes the
  random numbers with 64 bits. onnxruntime 1.32 has no opset 22 kernel for them, so export with
  `--opset 21` to run a `temperature` above 0 there.

## References

- **Paper:** Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, et al., "Large Language
  Diffusion Models", NeurIPS 2025. <https://arxiv.org/abs/2502.09992>
- **Code:** <https://github.com/ML-GSAI/LLaDA>
- **Reference implementation:** `modeling_llada.py` with the released weights
  <https://huggingface.co/GSAI-ML/LLaDA-8B-Base> and
  <https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct>
- **Further reading:** Marianne Arriola et al., "Block Diffusion: Interpolating Between
  Autoregressive and Diffusion Language Models", 2025 <https://arxiv.org/abs/2503.09573>; "LLaDA
  1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models", 2025
  <https://arxiv.org/abs/2505.19223>; "LLaDA-MoE: A Sparse MoE Diffusion Language Model", 2025
  <https://arxiv.org/abs/2509.24389>; "LLaDA2.0: Scaling Up Diffusion Language Models to 100B", 2025
  <https://arxiv.org/abs/2512.15745>; "Improved Large Language Diffusion Models", 2026
  <https://arxiv.org/abs/2606.25331>; "LLaDA-V: Large Language Diffusion Models with Visual
  Instruction Tuning", 2025 <https://arxiv.org/abs/2505.16933>; "DiffusionGemma Technical Report",
  2026 <https://arxiv.org/abs/2608.00146>
