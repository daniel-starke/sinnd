---
name: Switch Transformer
aliases: [Switch]
authors: [William Fedus, Barret Zoph, Noam Shazeer]
organization: [Google]
published: 2021-01-11
venue: JMLR 2022
field: language
tags: [transformer, encoder-decoder, mixture-of-experts, moe, sparse, top-1-routing, expert-capacity, text-to-text]
parameters:
  switch-base-8: 619M / 223M
  Switch-Base: 7.4B / 0.2B
  Switch-Large: 26B / 0.7B
  Switch-XXL: 395B / 11B
  Switch-C: 1.6T
license: Apache-2.0
sinnd: faithful
---

# Switch Transformer

A [T5](t5.md) whose feed-forward layers are partly replaced by a set of experts, of which a router
chooses exactly one for every token. The number of parameters grows with the number of experts while
the computation per token stays the same. The paper scales the idea to 1.6 trillion parameters.

## Purpose and applications

Larger models are better, but every token pays for all parameters of a dense model. In a mixture of
experts each token uses only a small part. Earlier designs such as the
[sparsely-gated mixture of experts](sparse-mixture-of-experts.md) sent each token to two or more
experts, in the belief that the router cannot learn otherwise, and were complex and hard to train.
The paper shows that one expert per token is enough and works better, and collects techniques that
keep the training stable.

It is used as a sparse replacement of T5 and as a base for research on routing. The mixtures of
experts in later language models such as [Mixtral](mixtral.md) and [DeepSeek-V3](deepseek-v3.md)
build on the same layer but choose several experts again.

## Key innovations

- **Routing to one expert**: the token goes to the expert with the highest router probability, whose
  output is multiplied by that probability; this product lets the router learn. Compared with two
  experts per token it saves computation and communication (§2.1).
- **Expert capacity**: shapes must be fixed on TPUs, so that an expert has room for a fixed number
  of tokens: tokens divided by experts, times a capacity factor. Tokens without a place skip the
  layer through the residual connection, typically less than 1% (§2.2).
- **Simple balancing loss**: for every expert, the share of tokens times the share of router
  probability, summed and scaled by the number of experts and 0.01.
- **Stable training**: 32-bit floats only inside the router, initial weights with a tenth of the
  usual scale, and stronger dropout inside the experts for fine-tuning (§2.4).

## Architecture

Everything but the Switch layer is [T5](t5.md): encoder and decoder normalize the input of each
function, have no biases and add learned relative position biases to the attention scores. In every
second block a Switch layer replaces the feed-forward network. Its router is a linear layer with a
softmax over the experts; each expert is a feed-forward network of the usual size with weights of
its own. Reference variant: the released switch-base-8 with 12 + 12 blocks, width 768, 12 heads and
8 experts.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids with padding mask; start token and output text | `[N, T]`, `[N, L]` |
| Embedding | shared table | `[N, T, 768]`, `[N, L, 768]` |
| Encoder x12 | self-attention with position bias, dense or Switch layer | `[N, T, 768]` |
| Decoder x12 | causal self-attention, attention over the encoder output, dense or Switch layer | `[N, L, 768]` |
| Switch layer | router probabilities `[N, L, 8]`, best expert 768 → 3072 → 768 with ReLU, times its probability | `[N, L, 768]` |
| Output | normalization, times `1 / √768`, product with the transposed embedding table | `[N, L, 32128]` |
| Generation | most probable token in every step | `[N, max_len]` |

The models of the paper have the widths of T5-Base, T5-Large and T5-XXL (11B) with 128, 128 and 64
experts in every second layer. Switch-C is narrower (width 2080, 15 layers) with 2,048 experts in
every layer.

## Features

- The router adds one small matrix per layer and is deterministic at inference.
- The capacity is a setting of the model, not of its weights, and can be raised at inference.
- Released checkpoints with 8 to 2,048 experts, pre-trained on span corruption; they need
  fine-tuning before they solve a task.
- A sparse model can be distilled into a dense one of the size of T5-Base, which keeps about 30% of
  the gain.

## Compute and data

- **Training data:** C4, filtered web text with over 180 billion target tokens; the multilingual
  model uses mC4 with 101 languages.
- **Training cost:** Switch-Base with 64 experts reaches the quality of T5-Base in one seventh of
  its time on the same 32 TPUv3 cores. Switch-C reaches a given perplexity 4 times faster than
  T5-XXL with the same compute budget.
- **Results** after fine-tuning (Switch-Base and T5-Base of equal computation): GLUE 86.7 and 84.3,
  SuperGLUE 79.5 and 75.1, SQuAD 87.2 and 85.5. Switch-XXL, trained on half of the text: ANLI 65.7
  (before: 49.4), but SuperGLUE 87.5 against 89.3 for T5-XXL.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Sparsely-gated mixture of experts | 2017 | Several experts per token, noise in the router, between LSTM layers | [Sparsely-gated MoE](sparse-mixture-of-experts.md) |
| GShard | 2020 | Two experts per token in every second layer, translation model with 600B parameters | — |
| ST-MoE | 2022 | 269B parameters, additional loss on the size of the router logits | — |
| Expert choice | 2022 | Every expert chooses its tokens, so that all are filled equally | — |
| Mixtral | 2023 | Decoder only, two of eight SwiGLU experts in every layer, no capacity | [Mixtral](mixtral.md) |
| DeepSeek-V3 | 2024 | Many small experts with shared ones that see every token | [DeepSeek-V3](deepseek-v3.md) |

## Lineage

- **Predecessors:** [T5](t5.md) (architecture and training),
  [sparsely-gated mixture of experts](sparse-mixture-of-experts.md) (router, balancing), GShard
  (experts in Transformers, simplified balancing loss).
- **Successors:** ST-MoE, expert choice routing, [Mixtral](mixtral.md),
  [DeepSeek-V3](deepseek-v3.md).

## Strengths and weaknesses

### Strengths

- Many more parameters at the computation of a dense model, and better quality for the same training
  time.
- Simple: one linear layer decides, no noise and no combination of experts.
- Works with 2 to 2,048 experts.

### Weaknesses

- All experts must be kept in memory although each token uses one.
- Tokens beyond the capacity of an expert are not processed, so the output for a token can depend on
  the other tokens of the input.
- Better pre-training did not always carry over: Switch-XXL stays behind T5-XXL on SuperGLUE, and
  Switch-C behind the smaller Switch-XXL on SQuAD.
- Switch-XXL was sometimes unstable in training despite the techniques of the paper.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, L, D], context: [N, S, D], bias = nothing; heads: int, head_dim: int)
    -> (y: [N, L, D]) {
    """
    Attention of T5 without projection biases; the scores are not divided by the root of the head
    width, and `bias` adds the relative positions and masks to them.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(context; out=heads * head_dim, use_bias=false)
    v = Linear(context; out=heads * head_dim, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v, bias; heads, scale=1.0); out=D, use_bias=false)
}

layer FeedForward(x: [N, L, D]; hidden: int) -> (y: [N, L, D]) {
    """Two linear layers without biases and a ReLU: the dense layer and every expert."""
    y = Linear(ReLU(Linear(x; out=hidden, use_bias=false)); out=D, use_bias=false)
}

layer SwitchFFN(x: [N, L, D]; experts: int, capacity: int, hidden: int) -> (y: [N, L, D]) {
    """
    Switch layer (paper §2.1): the router sends every token to its most probable expert and
    scales the output of the expert with that probability. An expert takes the first `capacity`
    tokens of a text; the output for later ones is zero, so that only the residual connection
    passes them on.
    """
    (gate, expert) = TopK(Softmax(Linear(x; out=experts, use_bias=false)); k=1)
    chosen = Where(expert .== arange(experts), 1.0, 0.0)                # [N, L, experts]
    kept = gate .* Where(CumSum(chosen; axis=1) .<= capacity, chosen, 0.0)
    # every expert computes all tokens here, a sparse implementation only its own ones
    y = zeros([N, L, D])
    for i in 0:experts {
        y = y + kept[:, :, i:i + 1] .* FeedForward(x; hidden)
    }
}

layer Encoder(x: [N, T, D], @dtype(:int64) mask: [N, T]; layers: int, heads: int, head_dim: int,
              hidden: int, experts: int, capacity: int)
    -> (memory: [N, T, D], bias: [N, 1, 1, T]) {
    """
    The encoder of T5 with a Switch layer in every second block, starting with the second. All
    blocks use the same position biases; tokens with `mask` 0 are padding.
    """
    bias = Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0)
    positions = RelativePositionBias(; heads, rows=T)() .+ bias
    for i in 0:layers {
        h = RMSNorm(x; eps=1e-6)
        x = x + Attention(h, h, positions; heads, head_dim)
        h = RMSNorm(x; eps=1e-6)
        if i % 2 == 1 {
            x = x + SwitchFFN(h; experts, capacity, hidden)
        } else {
            x = x + FeedForward(h; hidden)
        }
    }
    memory = RMSNorm(x; eps=1e-6)
}

layer Decoder(x: [N, L, D], memory: [N, T, D], bias: [N, 1, 1, T]; layers: int, heads: int,
              head_dim: int, hidden: int, experts: int, capacity: int) -> (y: [N, L, D]) {
    """Causal self-attention, attention over the encoder output, Switch or dense layer."""
    positions = RelativePositionBias(; heads, rows=L, bidirectional=false)() .+ CausalMask(rows=L)
    positions = Expand(positions, [N, heads, L, L])
    cross = Expand(bias, [N, heads, L, T])
    for i in 0:layers {
        h = RMSNorm(x; eps=1e-6)
        x = x + Attention(h, h, positions; heads, head_dim)
        x = x + Attention(RMSNorm(x; eps=1e-6), memory, cross; heads, head_dim)
        h = RMSNorm(x; eps=1e-6)
        if i % 2 == 1 {
            x = x + SwitchFFN(h; experts, capacity, hidden)
        } else {
            x = x + FeedForward(h; hidden)
        }
    }
    y = RMSNorm(x; eps=1e-6)
}

model SwitchTransformer(@dtype(:int64) source: [N, T], @dtype(:int64) mask: [N, T],
                        @dtype(:int64) target: [N, L]; vocab: int = 32128, dim: int = 768,
                        layers: int = 12, heads: int = 12, head_dim: int = 64,
                        hidden: int = 3072, experts: int = 8, capacity: int = 64)
    -> (logits: [N, L, vocab]) {
    """
    The released switch-base-8: `target` is the start token (0, also the padding) followed by the
    output text, and `logits[:, t]` scores the token after `target[:, t]`. The output layer is
    the embedding table; the states are scaled by `1 / √dim` before it.
    """
    param words: [vocab, dim]
    (memory, bias) = Encoder(Gather(words, source), mask; layers, heads, head_dim, hidden, experts,
                             capacity)
    y = Decoder(Gather(words, target), memory, bias; layers, heads, head_dim, hidden, experts,
                capacity)
    logits = y / sqrt(dim) * words'
}

model SwitchTransformerGenerate(@dtype(:int64) source: [N, T], @dtype(:int64) mask: [N, T];
                                vocab: int = 32128, dim: int = 768, layers: int = 12,
                                heads: int = 12, head_dim: int = 64, hidden: int = 3072,
                                experts: int = 8, capacity: int = 64, max_len: int = 128,
                                pad: int = 0, eos: int = 1) -> (output: [N, max_len]) {
    """
    Greedy decoding: the most probable token in every step, until all texts ended with </s>. A
    decoder that keeps its keys and values routes one token per step, so that no expert is ever
    full; the capacity of the decoder is therefore the length of the text.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, head_dim, hidden, experts, capacity=max_len + 1)
    (memory, bias) = Encoder(Gather(words, source), mask; layers, heads, head_dim, hidden, experts,
                             capacity)
    tokens = Expand(arange(pad + 1, start=pad), [N, max_len + 1])       # start, then output
    ended = full([N], false)
    step = arange(1)
    while !All(ended), max=max_len {
        # the causal decoder reads the whole prefix again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens), memory, bias), step[0]; axis=1)
        token = Where(ended, pad, ArgMax(y / sqrt(dim) * words'; axis=-1))
        step = step + 1
        tokens = Where(arange(max_len + 1) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
    }
    output = tokens[:, 1:end]
}
```

- **Fidelity:** faithful: the released switch-base-8 with greedy decoding, 619,339,008 parameters as
  in the checkpoint, of which 222,977,280 are used per token. The capacity counts per text, as in
  `transformers`; the official code counts over groups of tokens of the batch. The search reads the
  whole prefix again in every step instead of keeping keys and values, which gives the same result
  because its decoder never drops a token. Left out: the losses, dropout, the noise of the router (0
  in the released configuration), beam search and the tokenizer.
- **Std ops:** `Linear`, `ScaledDotProductAttention`, `ReLU`, `TopK`, `Softmax`, `Where`, `arange`,
  `CumSum`, `zeros`, `Unsqueeze`, `RelativePositionBias`, `RMSNorm`, `CausalMask`, `Expand`,
  `Gather`, `sqrt`, `full`, `All`, `ArgMax`.
- **Local layers:** `Attention` (std `MultiHeadAttention` divides the scores by the root of the head
  width), `FeedForward`, `SwitchFFN` (std `MixtureOfExperts` has no capacity), `Encoder`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (1,120 and 537 nodes; the generation is a `Loop`);
  the weights exceed the 2 GiB of a protobuf file, so use `--external-data`. All experts compute all
  tokens, the export saves no computation. With the released weights the logits agree with
  `transformers` within 3e-4 on values down to -107 for texts of up to 60 tokens with padding, with
  the capacity of 64 and with 4, which drops many tokens. The generated texts are equal; *"A
  <extra_id_0> walks into a bar and orders a <extra_id_1> with <extra_id_2> pinch of <extra_id_3>."*
  is completed with *man*, *beer*, *a* and *salt*.

## References

- **Paper:** William Fedus, Barret Zoph, Noam Shazeer, "Switch Transformers: Scaling to Trillion
  Parameter Models with Simple and Efficient Sparsity", JMLR 2022.
  <https://arxiv.org/abs/2101.03961>
- **Code:** `moe.py` in
  <https://github.com/tensorflow/mesh/blob/master/mesh_tensorflow/transformer/moe.py>
- **Reference implementation:** `SwitchTransformersForConditionalGeneration` in Hugging Face
  `transformers` with the released weights <https://huggingface.co/google/switch-base-8>
- **Further reading:** Dmitry Lepikhin et al., "GShard: Scaling Giant Models with Conditional
  Computation and Automatic Sharding", 2020 <https://arxiv.org/abs/2006.16668>; Barret Zoph et al.,
  "ST-MoE: Designing Stable and Transferable Sparse Expert Models", 2022
  <https://arxiv.org/abs/2202.08906>; Yanqi Zhou et al., "Mixture-of-Experts with Expert Choice
  Routing", 2022 <https://arxiv.org/abs/2202.09368>
