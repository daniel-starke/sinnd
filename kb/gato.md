---
name: Gato
authors: [Scott Reed, Konrad Żołna, Emilio Parisotto, Sergio Gómez Colmenarejo, Alexander Novikov, et al.]
organization: [DeepMind]
published: 2022-05-12
venue: TMLR 2022
field: reinforcement-learning
fields: [robotics, multimodal, language]
tags: [generalist-agent, transformer, decoder-only, transformer-xl, tokenization, imitation-learning, multi-task, multimodal, geglu]
parameters:
  Gato 1.18B: 1.18B
  Gato 364M: 364M
  Gato 79M: 79M
sinnd: simplified
---

# Gato

Gato is one network with one set of weights that plays Atari, stacks blocks with a robot arm,
describes images and chats. It turns everything into a single row of tokens and predicts the next
one, like a language model.

## Purpose and applications

Agents are usually trained for one task, with inputs and outputs made for it. Gato asks how far a
single model gets when it only imitates: 604 control tasks with very different screens, sensors and
movements, together with text and images.

It showed that this works, though mostly below the level of the experts it learned from. Its size
was limited so that it can control a robot in real time. The idea to write movements as tokens led
to vision-language-action models such as [OpenVLA](openvla.md).

## Key innovations

- **One row of tokens for everything**: text as usual; buttons as whole numbers; measured values and
  movements rounded to 1,024 steps after a logarithmic compression; images as squares of 16x16
  pixels.
- **Time steps in order**: first what the agent sees, then a separator, then what it does. Only text
  and actions are predicted.
- **Examples instead of task numbers**: a demonstration in front of the row tells the model which
  task to do. A quarter of the training data has such a beginning.
- **One set of weights for many bodies**: the same outputs mean buttons in one task and joint
  movements in another; the context decides.

## Architecture

Reference variant: the largest model at work on a robot with one camera.

| Stage | Operation | Output shape |
|---|---|---|
| Image | squares of 16x16 pixels, a small ResNet block for each, learned vectors for row and column | `[N, 64, 2048]` |
| Measured values | mu-law, 1,024 steps, look-up table | `[N, P, 2048]` |
| Row | image, values, separator, actions so far; a learned vector for the number within the step | `[N, T, 2048]` |
| Transformer | 24 blocks with 16 heads and GEGLU, norm in front | `[N, T, 2048]` |
| Next token | norm, product with the look-up table | `[N, T, 33025]` |

Tokens below 32,000 are pieces of words, and those below 1,024 also stand for buttons. The next
1,024 are measured values and movements. The model draws an action one number after the other and
then receives the next observation. It sees the last 1,024 tokens; at work it keeps them as memory
in the way of [Transformer-XL](transformer-xl.md), which was not used in training.

**Smaller models:** 364M has 12 blocks of width 1,536, 79M has 8 blocks of width 768.

## Features

- **Input:** text, images of any size, buttons and measured values in any order.
- **Output:** text or actions, one token at a time.
- **Context:** 1,024 tokens; an image of 128x128 pixels takes 64 of them.
- **New tasks:** by a demonstration in the context or by fine-tuning on a few.
- **Checkpoints:** none.

## Compute and data

- **Training data:** 63 million episodes of 596 tasks, 1.5 trillion tokens, mostly from trained
  agents; text and images make up 14.7% of each batch.
- **Training:** 1 million steps with 512 rows on a slice of 16x16 TPU v3 for 4 days.
- **Control:** more than half of the experts' score on over 450 of 604 tasks. On 23 Atari games it
  is as good as an average person or better.
- **Stacking blocks with a real robot:** 50.2% success with new shapes, a policy made for this task
  49%.
- **Larger is better:** for the same number of training tokens the score grows from 79M over 364M to
  1.18B.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Specialist for Meta-World | 2022 | 79M, trained on 50 tasks with a robot arm only; 96.6% success | — |
| Specialist for Atari | 2022 | trained on 51 games only; at least human level on 44 | — |
| RT-1 | 2022 | 35M, for real robots; tokens of an EfficientNet | — |
| RT-2 | 2023 | starts from a large vision-language model | — |
| OpenVLA | 2024 | the same with open weights | [OpenVLA](openvla.md) |

## Lineage

- **Predecessors:** [Decision Transformer](decision-transformer.md), [GPT](gpt.md),
  [Transformer-XL](transformer-xl.md), [Vision Transformer](vision-transformer.md),
  [WaveNet](wavenet.md) (mu-law).
- **Successors:** RT-1, RT-2, [OpenVLA](openvla.md).

## Strengths and weaknesses

### Strengths

- One model for very different tasks and bodies.
- Simple training without rewards.
- With fine-tuning it learns most new tasks from fewer examples than a model that starts from
  nothing.
- New kinds of data only need a way to become tokens.

### Weaknesses

- Weaker than specialists on most tasks; it cannot get better than its data.
- The context is short: a few steps when images are large.
- One token at a time is slow for robots with many joints.
- Neither weights nor code are published.

## SiNND

```sinnd
import std.nn

# --- everything becomes tokens ---

layer WholeNumber(@dtype(:int64) x: [S...]; most: int) -> (y: [S...]) {
    """The value as an integer from 0 to `most`."""
    y = min(max(x, 0), most)
}

layer NumberTokens(x: [S...]; first: int, bins: int, compand: bool = true) -> (tokens: [S...]) {
    """
    Continuous values as tokens from `first` on. Mu-law companding brings large values into -1..1
    and keeps small ones apart; then `bins` equal steps. Actions are in -1..1 already.
    """
    if compand {
        x = sign(x) .* log(abs(x) * 100.0 + 1.0) / log(256.0 * 100.0 + 1.0)
    }
    # how many of the borders between the steps lie below the value
    borders = (arange(bins - 1, step=1.0) + 1.0) * (2.0 / bins) - 1.0
    tokens = Sum(Where(Unsqueeze(x, axis=-1) .>= borders, 1, 0), axes=-1) + first
}

layer Middle(; count: int, bins: int) -> (index: [count]) {
    """
    Where each of `count` patches lies, from 0 to `bins`: the middle of its first and last step. In
    training a random step in between is used.
    """
    let share = 1.0 * bins / count
    start = round(arange(count, step=1.0) * share)
    stop = round((arange(count, step=1.0) + 1.0) * share)
    index = WholeNumber(round((start + stop) / 2.0); most=bins - 1)
}

layer PatchEmbedding(images: [N, I, 3, H, W]; dim: int, patch: int, width: int = 128,
                     bins: int = 128) -> (y: [N, I * (H / patch) * (W / patch), dim]) {
    """
    One vector per square of `patch` pixels in reading order: a ResNet block that sees only this
    square, and learned vectors for its row and column in the image. Colors are given in 0..1.
    """
    param rows: [bins, dim]
    param columns: [bins, dim]
    let R = H / patch
    let Q = W / patch
    let A = patch
    let B = patch
    # -1..1, divided by the square root of the patch size
    x = (images * 2.0 - 1.0) / sqrt(1.0 * patch)
    x = Rearrange(x, [N, I, C, (R, A), (Q, B)], [(N, I, R, Q), C, A, B])
    x = Conv(x, out=width, kernel=8, stride=8)
    h = Conv(GELU(GroupNorm(x; groups=32)), out=width, kernel=3, pad=:same)
    x = x + Conv(GELU(GroupNorm(h; groups=32)), out=width, kernel=3, pad=:same)
    x = Rearrange(Linear(Flatten(x), out=dim), [(N, I, R, Q), D], [N, I, R, Q, D])
    x = x .+ Unsqueeze(Gather(rows, Middle(; count=R, bins)()), axis=1)
    x = x .+ Gather(columns, Middle(; count=Q, bins)())
    y = Rearrange(x, [N, I, R, Q, D], [N, (I, R, Q), D])
}

layer Embed(@dtype(:int64) tokens: [N, T], @dtype(:int64) place: [N, T], images: [N, I, 3, H, W],
            table: [V, D]; patch: int, places: int) -> (y: [N, T, D]) {
    """
    Vectors of all tokens. A token `V` stands for a patch, taken from the images in order. `place`
    is the number of the token within its time step; all actions share the last place.
    """
    param local: [places + 1, D]
    here = tokens .== V
    patches = PatchEmbedding(images; dim=D, patch)
    let S = I * (H / patch) * (W / patch)
    number = min(max(CumSum(Where(here, 1, 0), axis=1) - 1, 0), S - 1)
    row = number .+ Unsqueeze(arange(N) * S, axis=1)
    seen = Gather(Rearrange(patches, [N, S, D], [(N, S), D]), row)
    y = Where(Unsqueeze(here, axis=2), seen, Gather(table, min(tokens, V - 1)))
    y = y + Gather(local, place)
}

# --- the transformer ---

layer RelativeAttention(x: [N, T, D], context: [N, K, D], waves: [K, D], mask: [N, 1, T, K];
                        heads: int) -> (y: [N, T, D]) {
    """
    Attention of Transformer-XL. A score depends on the content of query and key and on their
    distance, so what was computed for past steps stays valid as memory.
    """
    let W = D / heads
    param u: [heads, 1, W]
    param v: [heads, 1, W]
    q = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, W)], [N, heads, T, W])
    k = Rearrange(Linear(context, out=D, use_bias=false), [N, K, (heads, W)], [N, heads, W, K])
    values = Rearrange(Linear(context, out=D, use_bias=false), [N, K, (heads, W)], [N, heads, K, W])
    r = Rearrange(Linear(waves, out=D, use_bias=false), [K, (heads, W)], [heads, W, K])
    scores = (q .+ u) * k + RelativeShift((q .+ v) * r)
    a = Softmax(scores / sqrt(1.0 * W) .+ mask) * values
    y = Linear(Rearrange(a, [N, heads, T, W], [N, T, (heads, W)]), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D], memory: [L, N, M, D], known: [N, M]; heads: int, hidden: int)
    -> (y: [N, T, D], inputs: [L, N, T, D]) {
    """
    `L` blocks with the norm in front. Every token sees itself, the earlier ones and the `known`
    part of the memory. `inputs` is what later steps need as memory.
    """
    let K = M + T
    waves = SinusoidalPositions(arange(-1, start=K - 1, step=-1.0); dim=D, order=:sin_cos)
    past = Expand(Unsqueeze(Unsqueeze(known, axis=1), axis=1), [N, 1, T, M])
    own = Where(Unsqueeze(arange(T), axis=1) .>= arange(T), 1.0, 0.0)
    mask = Where(Concat(past, Expand(own, [N, 1, T, T]), axis=3) .> 0.5, 0.0, -1e9)
    inputs = for i in 0:L {
        yield x
        both = LayerNorm(Concat(memory[i], x, axis=1))
        x = x + RelativeAttention(both[:, M:end], both, waves, mask; heads)
        x = x + GatedMLP(LayerNorm(x); hidden=hidden ÷ 2, act=GELU)
    }
    inputs = Stack(inputs..., axis=0)
    y = LayerNorm(x)
}

# --- models ---

model Gato(@dtype(:int64) tokens: [N, T], @dtype(:int64) place: [N, T], images: [N, I, 3, H, W];
           H: int = 128, W: int = 128, patch: int = 16, vocab: int = 33025, places: int = 512,
           dim: int = 2048, layers: int = 24, heads: int = 16, hidden: int = 8192)
    -> (logits: [N, T, vocab]) {
    """
    Gato 1.18B as in training: `logits[:, t]` scores the token after `tokens[:, t]`. Tokens below
    32,000 are text, those below 1,024 also buttons and other discrete values, the next 1,024
    continuous values, 33,024 separates observation and action, and 33,025 stands for a patch.
    """
    param table: [vocab, dim]
    x = Embed(tokens, place, images, table; patch, places)
    (y, _) = Decoder(x, zeros([layers, N, 0, dim]), zeros([N, 0]); heads, hidden)
    logits = y * table'
}

model GatoAgent(image: [N, 3, H, W], senses: [N, P], memory: [layers, N, M, dim], known: [N, M];
                H: int = 128, W: int = 128, P: int = 16, actions: int = 7, M: int = 1024,
                patch: int = 16, vocab: int = 33025, places: int = 512, dim: int = 2048,
                layers: int = 24, heads: int = 16, hidden: int = 8192, first: int = 32000,
                bins: int = 1024, temperature: float = 1.0)
    -> (action: [N, actions], next_memory: [layers, N, M, dim], next_known: [N, M]) {
    """
    One time step of a robot: it sees an image and `P` measured values and draws `actions` numbers
    in -1..1, one token after the other. The memory holds the last `M` tokens, at first those of a
    demonstration of the task; `known` is 0 where there are none yet.
    """
    param table: [vocab, dim]
    let S = (H / patch) * (W / patch)
    let T = S + P + 1 + actions
    let embed = Embed(; patch, places)
    let decoder = Decoder(; heads, hidden)
    images = Unsqueeze(image, axis=1)
    seen = Expand(arange(vocab + 1, start=vocab), [N, S])
    end_of_senses = Expand(arange(vocab, start=vocab - 1), [N, 1])
    empty = Expand(arange(first + 1, start=first), [N, actions])
    tokens = Concat(seen, NumberTokens(senses; first, bins), end_of_senses, empty, axis=1)
    place = Expand(Where(arange(T) .< S + P + 1, min(arange(T), places - 1), places), [N, T])
    scan step in arange(actions) {
        (y, _) = decoder(embed(tokens, place, images, table), memory, known)
        logits = Gather(y, step + (S + P), axis=1) * table[first:first + bins]'
        noise = -log(-log(max(random_uniform_like(logits), 1e-30)))
        token = Unsqueeze(ArgMax(logits / temperature + noise; axis=1) + first, axis=1)
        tokens = Where(arange(T) .== step + (S + P + 1), token, tokens)
    }
    values = (arange(bins, step=1.0) + 0.5) * (2.0 / bins) - 1.0
    action = Gather(values, tokens[:, S + P + 1:end] - first)
    (_, inputs) = decoder(embed(tokens, place, images, table), memory, known)
    next_memory = Concat(memory, inputs, axis=2)[:, :, T:end]
    next_known = Concat(known, ones([N, T]), axis=1)[:, T:end]
}
```

- **Fidelity:** simplified: `Gato` is the model as in training, `GatoAgent` one step of a robot with
  its memory, both with the settings of the paper. Left out: splitting text into tokens, dropping
  whole layers in training, and the loss.
- **Attention:** the paper does not say how tokens far apart know their distance. The block uses the
  relative attention of Transformer-XL, for two reasons: the agent uses the memory of this model,
  and only so the sizes come out. With it, and with 8,192 hidden units split into the two halves of
  the GEGLU, the three models have 1,178M, 365M and 79M parameters; the paper says 1.18B, 364M and
  79M. With plain attention they would have 1,077M, 336M and 74M.
- **Encoder of the patches:** the paper shows one residual block with group normalization in 32
  groups and GELU, but no widths. Assumed are a convolution of 8x8 pixels to 128 channels in front
  and a linear layer behind.
- **Separator:** the paper does not give its number; here it is 33,024. The token 33,025 marks the
  place of a patch and is not predicted.
- **Checked:** against a separate transcription of the paper with random weights at a small size,
  which computes attention for each pair of tokens and encodes one patch at a time: scores agree
  within 1e-5 for values up to 12, with the positions of the paper's example of 80x64 pixels. Over
  three steps `GatoAgent` with its memory chooses the same actions as the transcription, which reads
  the whole row again.
- **Actions:** drawn among the 1,024 tokens for values; each stands for the middle of its step.
- **Parameters:** 1,178,176,384 for the largest model.
- **Std ops:** `min`, `max`, `sign`, `log`, `abs`, `arange`, `Sum`, `Where`, `Unsqueeze`, `round`,
  `sqrt`, `Rearrange`, `Conv`, `GELU`, `GroupNorm`, `Linear`, `Flatten`, `Gather`, `CumSum`,
  `RelativeShift`, `Softmax`, `SinusoidalPositions`, `Expand`, `Concat`, `LayerNorm`, `GatedMLP`,
  `Stack`, `zeros`, `random_uniform_like`, `ArgMax`, `ones`.
- **Local layers:** `WholeNumber`, `NumberTokens`, `Middle`, `PatchEmbedding`, `Embed`,
  `RelativeAttention`, `Decoder`.
- **ONNX:** exports with `sinnd-onnx`, 1,185 nodes for `Gato` and 1,238 for `GatoAgent`; the weights
  need `--external-data`. onnxruntime draws the random numbers in the loop of `GatoAgent` only up to
  opset 21 (`--opset 21`).

## References

- **Paper:** Scott Reed, Konrad Żołna, Emilio Parisotto, Sergio Gómez Colmenarejo, Alexander
  Novikov, Gabriel Barth-Maron, Mai Giménez, Yury Sulsky, Jackie Kay, Jost Tobias Springenberg, Tom
  Eccles, Jake Bruce, Ali Razavi, Ashley Edwards, Nicolas Heess, Yutian Chen, Raia Hadsell, Oriol
  Vinyals, Mahyar Bordbar, Nando de Freitas, "A Generalist Agent", TMLR 2022.
  <https://arxiv.org/abs/2205.06175>
- **Code:** not published
- **Reference implementation:** <https://github.com/OrigamiDream/gato> and
  <https://github.com/ManifoldRG/NEKO>, both independent
- **Further reading:** Zihang Dai et al., "Transformer-XL: Attentive Language Models Beyond a
  Fixed-Length Context", ACL 2019, <https://arxiv.org/abs/1901.02860>; Anthony Brohan et al., "RT-1:
  Robotics Transformer for Real-World Control at Scale", 2022, <https://arxiv.org/abs/2212.06817>;
  Anthony Brohan et al., "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic
  Control", 2023, <https://arxiv.org/abs/2307.15818>
