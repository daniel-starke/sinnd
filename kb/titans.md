---
name: Titans
aliases: [Titans MAC, Titans MAG, Titans MAL, Neural Long-Term Memory, LMM]
authors: [Ali Behrouz, Peilin Zhong, Vahab Mirrokni]
organization: [Google Research]
published: 2024-12-31
venue: NeurIPS 2025
field: sequence
fields: [language, time-series]
tags: [test-time-training, neural-memory, associative-memory, gradient-descent, momentum, weight-decay, long-context, linear-time, attention, hybrid, language-model, decoder]
parameters:
  Titans 170M: 170M
  Titans 340M: 340M
  Titans 400M: 400M
  Titans 760M: 760M

sinnd: simplified
---

# Titans

Titans is a family of sequence models built around a neural long-term memory module whose weights
are trained on every input at test time by gradient descent with momentum and adaptive weight decay.
The memory is a small network instead of a vector or a matrix, and it is combined with attention
over recent tokens. At 340M to 760M parameters the paper reports a lower perplexity than
Transformers, Mamba, TTT and Gated DeltaNet and a better recall of facts in long texts.

## Purpose and applications

Transformers keep the keys and values of all past tokens, so that their cache grows with the text,
while linear recurrent models compress the past into a vector or matrix of fixed size, which limits
what they recall. Titans uses the weights of a small network as the state, which learns to memorize
the text while it is read, also after training. Attention serves as the short-term memory, the
network as the long-term memory.

As in [TTT layers](ttt.md) the network is trained by gradient descent on an inner loss, here on
recalling the value that belongs to a key. Titans adds a momentum, by which a surprising moment also
has an effect on the tokens after it, and a decay, by which the memory can forget. The paper
evaluates language modeling, finding facts in long texts, DNA classification and time series.

## Key innovations

- **Neural long-term memory with momentum and forgetting** (§3.1): the memory `M` is a network that
  every token trains on `|M(k_t) - v_t|²` with its key and value: `S_t = η_t S_t-1 - θ_t ∇ℓ` and
  `M_t = (1 - α_t) M_t-1 + S_t`. The gradient is the momentary surprise, `S` the past surprise. The
  momentum `η`, the learning rate `θ` and the forgetting `α` depend on the token. The memory is read
  with a query, `M_t(q_t)`, without changing it.
- **Deep memory** (§3.1, §5.5): the memory has one to four layers; the perplexity falls with every
  layer, while training gets slower.
- **Persistent memory** (§3.3): learned tokens before the text, the same for all texts, hold
  knowledge about the task and take attention away from the first tokens of the text.
- **Three ways to combine the memory with attention** (§4): memory as a context (MAC), as a gate
  (MAG) and as a layer (MAL). LMM is the memory without attention.
- **Parallel training** (§3.2): as in TTT, the gradients of a chunk of tokens can be taken at the
  weights before it, and the momentum is a linear recurrence, which a parallel scan computes.

## Architecture

Reference variant: Titans (MAC) of the smallest size, 12 blocks of width 768 with 16 heads. The
paper names only the sizes (170M, 340M, 400M and 760M parameters); blocks, width and heads are those
that the authors give for the same sizes in the follow-up ATLAS.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the Llama 2 tokenizer, 32,000 tokens | `[N, T]` |
| Embedding | learned 32,000 x 768 table | `[N, T, 768]` |
| 12 blocks | RMS norm; the text is cut into segments of `C` tokens, read one after the other | `[N, C, 768]` each |
| | recall: the memory before the segment, read with the queries of the segment | `[N, C, 768]` |
| | attention of the segment to the persistent tokens, the recalled ones and itself | `[N, C, 768]` |
| | every output of the attention trains the memory and then reads it | `[N, C, 768]`, state two matrices and their momentum |
| | norm, gate and linear, residual | `[N, T, 768]` |
| | RMS norm, SwiGLU, residual | `[N, T, 768]` |
| Output | RMS norm, product with the token table | `[N, T, 32000]` |

- **Memory as a context (MAC):** the row above. Attention decides what is stored, and the memory
  hands down information from earlier segments.
- **Memory as a gate (MAG):** the memory reads the text itself. Its normalized output is a gate for
  attention in a sliding window over the text and the persistent tokens.
- **Memory as a layer (MAL):** the memory reads the text first, and attention in a sliding window
  reads the output of the memory.

Queries, keys and values pass a depthwise convolution and SiLU, and queries and keys are scaled to
length 1 (§4.4). The paper leaves many details open: size and activation of the memory, the lengths
of segments, windows and persistent memory, positions, the form of the gates and how the segments
stay causal. The notes below list what the block assumes.

## Features

- **State of fixed size:** the weights of the memory and their momentum, with the sizes of the block
  below 9.4M numbers per layer and text. MAC and MAG also need the tokens of the current segment or
  window.
- **Learning while reading:** the memory changes with every token, in training and in use; all other
  weights are fixed after training.
- **Context:** trained with 4K tokens; the paper evaluates texts of more than 2M tokens.
- **Checkpoints and code:** none from the authors, who announced to publish the code. The best known
  implementation is the unofficial `lucidrains/titans-pytorch` (MIT), which has its own design in
  many details.

## Compute and data

- **Training data:** FineWeb-Edu, 15B tokens for the models with 170M, 340M and 400M parameters and
  30B for 760M.
- **Training cost:** not reported; AdamW with learning rate `4e-4`, batches of 0.5M tokens,
  sequences of 4K tokens. The memory trains slightly slower than Mamba-2 and Gated DeltaNet; MAL is
  faster than all of them thanks to the optimized kernels for attention (Figure 9).
- **Results, language** (Table 1, 760M): perplexity on WikiText of 20.04 for LMM, 19.93 for MAC,
  18.61 for MAG and 19.07 for MAL, against 25.21 for the Transformer, 22.94 for Mamba-2, 24.17 for
  TTT, 21.18 for Gated DeltaNet and 19.88 for its hybrid with attention. The average accuracy of the
  reasoning tasks is 52.51 for MAC and 52.50 for MAG, 48.69 for the Transformer.
- **Results, long texts** (Table 2, needle in a haystack with 16K tokens): MAC finds 98.4% of the
  pass keys, 97.4% of the numbers and 95.2% of the words, LMM 96.2%, 80.2% and 80.6%, TTT 88.4%,
  4.4% and 0%. On BABILong MAC is better than all compared models, also much larger ones.
- **Ablation** (Table 5): the perplexity of LMM rises from 27.01 to 28.49 with a linear memory,
  28.73 without convolution, 28.98 without momentum, 29.04 without forgetting and 27.63 without the
  persistent tokens.
- **Other tasks:** as a replacement of the Mamba layer in Simba, the memory has the lowest error on
  the seven time series data sets of the paper; on DNA it is on a par with other models.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Titans MAG, MAL, LMM | 2024 | Other ways to combine memory and attention, or no attention (`variant` of the block) | — |
| Miras | 2025 | Framework by the same authors that describes such memories by their loss, their way of forgetting and their optimizer | — |
| ATLAS | 2025 | Every step optimizes the memory for the last tokens instead of the current one, with the optimizer Muon | — |

## Lineage

- **Predecessors:** [TTT layers](ttt.md) (a network as the state, trained while reading),
  [Gated DeltaNet](gated-deltanet.md) (a linear memory with forgetting),
  [Recurrent Memory Transformer](recurrent-memory-transformer.md) (segments with a memory), and
  models with an external memory such as the [Neural Turing Machine](neural-turing-machine.md).
- **Successors:** the models of Miras and ATLAS.

## Strengths and weaknesses

### Strengths

- Recalls facts in long texts better than the linear recurrent models of the paper, and MAC keeps
  this up to the longest texts tested.
- Lowest perplexity of the compared models at 340M, 400M and 760M parameters (MAG or MAL).
- Every part of the memory helps: depth, momentum, forgetting, convolution and persistent tokens.

### Weaknesses

- No official code, configuration or weights, and a description with gaps. An independent
  reimplementation at a small scale (Titans Revisited, 2025) finds that the memory helps, but that
  the model does not always beat the baselines because the text is cut into segments.
- Every token needs a gradient step through a network, and the state is large.
- Tested up to 760M parameters only.

## SiNND

```sinnd
import std.nn

layer Projection(x: [N, T, D]; unit: bool = false) -> (y: [N, T, D]) {
    """
    Linear map, depthwise convolution over a token and the three before it, and SiLU (paper §4.4).
    With `unit` every vector is scaled to length 1.
    """
    u = Conv(Linear(x, out=D, use_bias=false)', out=D, kernel=4, pad=(3, 0), groups=D)'
    y = SiLU(u)
    if unit {
        y = L2Normalize(y)
    }
}

layer ReadMemory(q: [N, T, D], W1: [N, D, H], W2: [N, H, D]) -> (y: [N, T, D]) {
    """
    The memory `M(q) = q + GELU(q W1) W2`, a network whose weights are the state (paper Eq. 15);
    every sequence has its own weights.
    """
    y = q + GELU(q * W1) * W2
}

layer NeuralMemory(x: [N, T, D], W1: [N, D, H], W2: [N, H, D], S1: [N, D, H], S2: [N, H, D];
                   query: layer)
    -> (y: [N, T, D], next_W1: [N, D, H], next_W2: [N, H, D], next_S1: [N, D, H],
        next_S2: [N, H, D]) {
    """
    Neural long-term memory (paper §3.1). Every token trains the memory with one step of gradient
    descent on `|M(k_t) - v_t|²` with momentum and weight decay, `S_t = η_t S_t-1 - θ_t ∇_t` and
    `M_t = (1 - α_t) M_t-1 + S_t`, and then reads it with its query. The decay `α`, the momentum
    `η` and the learning rate `θ` depend on the token.
    """
    k = Projection(x; unit=true)
    v = Projection(x)
    q = query(x)
    rates = Sigmoid(Linear(x, out=3))
    y = scan (k_t, v_t, q_t, rates_t) in (k, v, q, rates), axis=1 {
        key = Unsqueeze(k_t, axis=1)
        a = key * W1
        h = GELU(a)
        error = 2.0 * (key + h * W2 - Unsqueeze(v_t, axis=1))
        slope = 0.5 * (1.0 + Erf(a / sqrt(2.0))) + 0.3989423 * a .* exp(-0.5 * a .* a)
        (alpha, eta, theta) = Split(Unsqueeze(rates_t, axis=-1), (1, 1, 1), axis=1)
        S1 = eta .* S1 - theta .* (key' * (error * W2' .* slope))
        S2 = eta .* S2 - theta .* (h' * error)
        W1 = (1.0 - alpha) .* W1 + S1
        W2 = (1.0 - alpha) .* W2 + S2
        yield ReadMemory(Unsqueeze(q_t, axis=1), W1, W2)[:, 0]
    }
    next_W1 = W1
    next_W2 = W2
    next_S1 = S1
    next_S2 = S2
}

layer Attention(x: [N, T, D], context: [N, S, D], mask: [T, S]; heads: int) -> (y: [N, T, D]) {
    """Multi-head attention of the tokens `x` to the tokens `context`, without positions."""
    q = Linear(x, out=D, use_bias=false)
    k = Linear(context, out=D, use_bias=false)
    v = Linear(context, out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v, mask; heads), out=D, use_bias=false)
}

layer TitansMixer(x: [N, T, D]; variant: enum(:mac, :mag, :mal, :lmm), heads: int,
                  segment: int, persistent: int, hidden: int) -> (y: [N, T, D]) {
    """
    The four ways of using the memory (paper §4). `:mac` (memory as context): attention within
    segments, which also sees the persistent tokens and what the memory recalls for the segment,
    and whose output is stored in the memory. `:mag` (memory as gate): attention in a sliding
    window, multiplied by a gate from the memory. `:mal` (memory as layer): the same attention
    over the output of the memory. `:lmm`: the memory alone. A linear gate precedes the output
    layer.

    Args:
        segment: length of a segment or of the sliding window.
        persistent: number of learned tokens before the text.
    """
    param tokens: [persistent, D]
    param start1: [D, hidden]
    param start2: [hidden, D]
    let query = Projection(; unit=true)
    let attend = Attention(; heads)
    prefix = Expand(Unsqueeze(tokens, axis=0), [N, persistent, D])
    W1 = Expand(Unsqueeze(start1, axis=0), [N, D, hidden])
    W2 = Expand(Unsqueeze(start2, axis=0), [N, hidden, D])
    S1 = zeros([N, D, hidden])
    S2 = zeros([N, hidden, D])
    if variant == :mac {
        order = arange(segment)
        causal = Where(Unsqueeze(order, axis=1) .>= order, 0.0, -inf)
        # a token sees what was recalled for itself and for the tokens before it
        mask = Concat(zeros([segment, persistent]), causal, causal, axis=1)
        parts = Rearrange(x, [N, (G, segment), D], [G, N, segment, D])
        outputs = scan part in parts, axis=0 {
            recalled = ReadMemory(query(part), W1, W2)
            seen = attend(part, Concat(prefix, recalled, part, axis=1), mask)
            (output, W1, W2, S1, S2) = NeuralMemory(seen, W1, W2, S1, S2; query)
            yield output
        }
        u = Rearrange(outputs, [G, N, segment, D], [N, (G, segment), D])
    } else {
        text = Concat(prefix, x, axis=1)
        (stored, _, _, _, _) = NeuralMemory(text, W1, W2, S1, S2; query)
        m = stored[:, persistent:end]
        distance = Unsqueeze(arange(T), axis=1) .- arange(T)
        window = Where((distance .>= 0) .& (distance .< segment), 0.0, -inf)
        mask = Concat(zeros([T, persistent]), window, axis=1)
        if variant == :mag {
            u = RMSNorm(attend(x, text, mask)) .* Sigmoid(RMSNorm(m))
        } else if variant == :mal {
            u = attend(m, stored, mask)
        } else {
            u = m
        }
    }
    y = Linear(RMSNorm(u) .* SiLU(Linear(x, out=D, use_bias=false)), out=D, use_bias=false)
}

model Titans(@dtype(:int64) ids: [N, T]; variant: enum(:mac, :mag, :mal, :lmm) = :mac,
             vocab: int = 32000, dim: int = 768, layers: int = 12, heads: int = 16,
             segment: int = 512, persistent: int = 4, hidden: int = 2048)
    -> (logits: [N, T, vocab]) {
    """
    Titans of the smallest size of the paper, by default with the memory as context, where the
    length `T` has to be a multiple of `segment`. `logits[:, t]` scores the token after
    `ids[:, t]`; the output layer is the token table.
    """
    param words: [vocab, dim]
    x = Gather(words, ids)
    for i in 0:layers {
        x = x + TitansMixer(RMSNorm(x); variant, heads, segment, persistent, hidden=4 * dim)
        x = x + GatedMLP(RMSNorm(x); hidden)
    }
    logits = RMSNorm(x) * words'
}
```

- **Fidelity:** simplified. The memory (Eq. 11 to 15) and the four variants (Eq. 21 to 31) follow
  the paper. It does not specify the rest, so the block assumes what the next six points name.
- **Assumed memory:** two layers with 4 times the width, GELU and a residual, as in Miras and ATLAS
  by the same authors, but without their layer norm.
- **Assumed rates:** `α`, `η` and `θ` are each a sigmoid of a linear function of the token, one
  number for all weights.
- **Assumed causal segments:** a token of a segment sees the recalled tokens of its own and of
  earlier positions, since the later ones would reveal the following tokens. The figure of the paper
  shows no such limit. For the same reason the output reads the memory after each token, not after
  the segment.
- **Assumed gates:** `norm(attention) ⊙ σ(norm(memory))` in MAG, and SiLU of a linear function of
  the token before the last layer in all variants.
- **Assumed attention:** plain, without positions; the convolutions start anew with every segment.
- **Assumed sizes:** segments of 512 tokens, 4 persistent tokens and a feed-forward network of
  2,048.
- **Checked:** no reference exists. The exported model agrees with a transcription of the equations
  that computes the gradients by automatic differentiation: at most 1.5e-5 difference (range -23 to
  30) for all four variants at two small sizes with random weights. A changed token never changes
  the scores before it.
- **Parameters:** 201,754,404 with the assumed sizes for MAC and MAL, 201,772,836 for MAG and
  173,442,852 for LMM; the paper calls this size 170M.
- **Std ops:** `Conv`, `Linear`, `SiLU`, `L2Normalize`, `GELU`, `Sigmoid`, `Unsqueeze`, `Erf`,
  `sqrt`, `exp`, `Split`, `ScaledDotProductAttention`, `Expand`, `zeros`, `arange`, `Where`,
  `Concat`, `Rearrange`, `RMSNorm`, `Gather`, `GatedMLP`.
- **Local layers:** `Projection`, `ReadMemory`, `NeuralMemory`, `Attention` and `TitansMixer`.
- **ONNX:** exports with `sinnd-onnx`: 447 nodes with 12 `Scan` loops over the segments, each with a
  loop over the tokens inside (1,743 nodes with the loop bodies). With MAC the length of the text
  has to be a multiple of `segment`; shorter texts can be filled up at the end.

## References

- **Paper:** Ali Behrouz, Peilin Zhong, Vahab Mirrokni, "Titans: Learning to Memorize at Test Time",
  NeurIPS 2025. <https://arxiv.org/abs/2501.00663>
- **Code:** none published by the authors
- **Reference implementation:** unofficial, <https://github.com/lucidrains/titans-pytorch> (MIT)
- **Further reading:** Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni, "It's All
  Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online
  Optimization", 2025 (Miras). <https://arxiv.org/abs/2504.13173>; Ali Behrouz, Zeman Li, Praneeth
  Kacham, et al., "ATLAS: Learning to Optimally Memorize the Context at Test Time", 2025.
  <https://arxiv.org/abs/2505.23735>; Gavriel Di Nepi, Federico Siciliano, Fabrizio Silvestri,
  "Titans Revisited: A Lightweight Reimplementation and Critical Analysis of a Test-Time Memory
  Model", 2025. <https://arxiv.org/abs/2510.09551>
