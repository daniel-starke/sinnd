---
name: Dreamer
aliases: [DreamerV1, DreamerV2, DreamerV3]
authors: [Danijar Hafner, Timothy Lillicrap, Jimmy Ba, Mohammad Norouzi]
organization: [University of Toronto, DeepMind, Google Brain]
published: 2019-12-03
venue: ICLR 2020
field: reinforcement-learning
fields: [robotics]
tags: [reinforcement-learning, world-model, model-based, recurrent, discrete-latents, actor-critic, imagination]
parameters:
  DreamerV3 12M: 10.5M
  DreamerV3 25M: 23.5M
  DreamerV3 50M: 41.7M
  DreamerV3 100M: 93.5M
  DreamerV3 200M: 166M
  DreamerV3 400M: 373M
license: MIT
sinnd: faithful
---

# Dreamer

Dreamer learns a model of its world from what it has seen and trains its policy inside that model,
on imagined sequences that never have to be played. The third version solves over 150 tasks with one
set of settings and was the first to find diamonds in Minecraft without human examples.

## Purpose and applications

Trying things out in the real world is slow. An agent with a good model can practice in its head.
Dreamer follows [World Models](world-models.md), but trains the whole model at once and the policy
by gradients instead of evolution.

It is used where data is scarce or tasks differ a lot: control from pixels, games, and robots, such
as one that learned to walk within an hour. It is a common baseline for agents with a model.

## Key innovations

- **Learning in imagination** (V1): from every recorded state the model runs on for 15 steps with
  the actions of the policy. Policy and value learn from these sequences only.
- **A state with two parts** (from PlaNet): a recurrent part that carries memory, and a random part
  that is drawn at each step, from the picture while acting and from the prediction in imagination.
- **Discrete random states** (V2): 32 variables with a number of classes each instead of normal
  distributions.
- **One setting for all tasks** (V3): inputs are compressed with a logarithm, rewards and values are
  predicted as distributions over a wide range, returns are scaled to a common size, and every class
  keeps a minimum probability of 1% divided by their number.

## Architecture

Reference variant: DreamerV3 with 200M parameters and pictures of 64x64.

| Stage | Operation | Output shape |
|---|---|---|
| Picture | colors, 0..1 | `[N, 3, 64, 64]` |
| Encoder | 4 convolutions of 5x5 with 128 to 256 filters, each with pooling, RMSNorm and SiLU | `[N, 4096]` |
| Sequence model | GRU in 8 groups; reads its state, the last random state and the last action | `[N, 8192]` |
| Posterior | dense layer over state and picture, one of 64 classes drawn for each of 32 variables | `[N, 32, 64]` |
| Prior | the same from the recurrent state alone, 2 dense layers | `[N, 32, 64]` |
| Policy | 3 dense layers of 1,024 units, softmax | `[N, actions]` |
| Value, reward | 3 and 1 dense layers, softmax over 255 values from -e²⁰ to e²⁰, mean | `[N]` |
| Decoder | small map from both states, 4 times doubled in size with convolutions | `[N, 3, 64, 64]` |

Dense layers are linear layers with RMSNorm and SiLU. All sizes follow from one number: the
recurrent state is 8 times as wide as the dense layers, the number of classes and the filters are a
sixteenth of it.

The model learns by drawing the pictures again and predicting the reward and the end of the episode,
while prior and posterior are pulled together. For continuous actions the policy is a normal
distribution; vectors as input go through 3 dense layers.

## Features

- **Input:** pictures, vectors or both, and the last action.
- **Output:** a discrete or continuous action; the decoder shows what the agent expects.
- **Memory:** the recurrent state, cleared at the start of an episode.
- **Sizes:** 12M to 400M parameters; larger models score higher and need less data.
- **Checkpoints:** none by the authors; others have trained the official code on some Atari games.

## Compute and data

- **Training of V3:** one Nvidia A100 per run: 7.7 days for an Atari game with 200 million screens,
  8.9 days for Minecraft, 0.1 days for Atari with 400,000 screens. V2 needed almost 10 days on a
  V100 for an Atari game.
- **Atari**, 57 games with 200 million screens, median / mean in percent of a human tester: V3 830 /
  3,381%, MuZero 693 / 3,054%, PPO 180 / 892%.
- **Atari with 400,000 screens:** mean 125%, median 49%.
- **Control from pixels**, 20 tasks with up to 1,000 points: V3 861 after 1 million steps; V1 823
  after 5 million, PlaNet 332.
- **Minecraft:** all runs found diamonds within 100 million steps, none of the other agents did.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| PlaNet | 2018 | the world model with planning instead of a policy | — |
| DreamerV1 | 2019 | normal distributions as random state; continuous control | — |
| DreamerV2 | 2020 | discrete random states, prior and posterior trained at different rates; 215% median on Atari | — |
| DayDreamer | 2022 | Dreamer on four real robots | — |
| DreamerV3 | 2023 | one setting for all tasks, the version of this block; `units` sets the size | — |
| Dreamer 4 | 2025 | transformer as world model; diamonds in Minecraft from recorded data only | — |

## Lineage

- **Predecessors:** [World Models](world-models.md), PlaNet, [VAE](vae.md), [GRU](gru.md),
  [A3C](a3c.md).
- **Successors:** DayDreamer, Dreamer 4; [MuZero](muzero.md) shares the learned model but searches
  in it.

## Strengths and weaknesses

### Strengths

- One setting for very different tasks.
- Learns from little data, and replayed data can be used many times.
- Discrete and continuous actions, pictures and vectors.
- Its imagination can be looked at.

### Weaknesses

- More computation per step than agents without a model.
- The decoder spends effort on details that do not matter, and small but important objects can get
  lost.
- The policy exploits errors of the model.
- Few released weights.

## SiNND

```sinnd
import std.nn

# --- parts ---

layer Dense(x: [B..., I]; out: int) -> (y: [B..., out]) {
    """The hidden layer used everywhere: linear, RMSNorm, SiLU."""
    y = SiLU(RMSNorm(Linear(x; out); eps=1e-4))
}

layer GroupLinear(x: [N, G, I]; out: int) -> (y: [N, G, out]) {
    """A linear layer per group, which saves weights: no value reads those of another group."""
    param weight: [G, I, out]
    param bias: [G, 1, out]
    y = Rearrange(Rearrange(x, [N, G, I], [G, N, I]) * weight .+ bias, [G, N, O], [N, G, O])
}

layer ConvNorm(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """RMSNorm over the channels of every place, then SiLU."""
    y = SiLU(RMSNorm(Rearrange(x, [N, C, H, W], [N, H, W, C]); eps=1e-4))
    y = Rearrange(y, [N, H, W, C], [N, C, H, W])
}

layer Pick(logits: [B..., K]; mix: float = 0.0) -> (choice: [B..., K]) {
    """
    A sample as a vector with a single 1. `mix` is the share of the uniform distribution that is
    added, so that no probability gets close to 0.
    """
    log_probs = log((1 - mix) * Softmax(logits) + mix / K)
    noise = -log(-log(max(random_uniform_like(logits), 1e-30)))
    choice = Where(ArgMax(log_probs + noise; axis=-1, keepdims=true) .== arange(K), 1.0, 0.0)
}

layer Expected(logits: [N, bins]) -> (x: [N]) {
    """
    Mean of a distribution over values from -e^20 to e^20, which lie closer together near 0. Values of
    equal size are taken in pairs, otherwise rounding errors of the large ones hide the result.
    """
    let half = bins ÷ 2
    p = Softmax(logits)
    size = exp((arange(half, step=1.0) + 1) * (20.0 / half)) - 1
    x = Sum((p[:, half + 1:end] - Gather(p, half - 1 - arange(half); axis=1)) .* size, axes=1)
}

# --- the world model ---

layer Encoder(image: [N, C, H, W]; depth: int) -> (tokens: [N, L]) {
    """Four convolutions, each halved by pooling. Pixels are given in 0..1."""
    let L = 4depth * (H ÷ 16) * (W ÷ 16)
    x = image - 0.5
    for m in (2, 3, 4, 4) {
        x = ConvNorm(MaxPool(Conv(x, out=m * depth, kernel=5, pad=:same), kernel=2))
    }
    tokens = Rearrange(x, [N, V, Y, X], [N, (Y, X, V)])
}

layer SequenceModel(h: [N, D], z: [N, S, K], action: [N, A]; units: int, groups: int = 8)
    -> (next: [N, D]) {
    """
    h_t = f(h_t-1, z_t-1, a_t-1), a GRU whose state is split into eight groups. All groups read the
    whole last step through small layers.
    """
    let width = D ÷ groups
    x = Concat(Dense(h; out=units), Dense(Flatten(z); out=units), Dense(action; out=units), axis=1)
    old = Rearrange(h, [N, (groups, width)], [N, groups, width])
    x = Concat(old, Expand(Unsqueeze(x, axis=1), [N, groups, 3units]), axis=2)
    x = Rearrange(GroupLinear(x; out=width), [N, G, V], [N, (G, V)])
    x = SiLU(RMSNorm(x; eps=1e-4))
    gates = GroupLinear(Rearrange(x, [N, (groups, width)], [N, groups, width]); out=3width)
    (reset, candidate, update) = Split(gates, (width, width, width), axis=2)
    update = Sigmoid(update - 1)
    new = update .* Tanh(Sigmoid(reset) .* candidate) + (1 - update) .* old
    next = Rearrange(new, [N, G, V], [N, (G, V)])
}

layer Prior(h: [N, D]; units: int, codes: int, classes: int) -> (logits: [N, codes, classes]) {
    """What z should be, judged from the past alone: used in imagination."""
    x = Linear(Dense(Dense(h; out=units); out=units), out=codes * classes)
    logits = Rearrange(x, [N, (codes, classes)], [N, codes, classes])
}

layer Posterior(h: [N, D], tokens: [N, L]; units: int, codes: int, classes: int)
    -> (logits: [N, codes, classes]) {
    """What z is, judged from the past and the picture."""
    x = Linear(Dense(Concat(h, tokens, axis=1); out=units), out=codes * classes)
    logits = Rearrange(x, [N, (codes, classes)], [N, codes, classes])
}

layer Decoder(h: [N, D], z: [N, S, K]; units: int, depth: int, channels: int, size: int,
              groups: int = 8) -> (image: [N, channels, size, size]) {
    """The picture that belongs to a state: from a small map, doubled in size four times."""
    let start = size ÷ 16
    let width = D ÷ groups
    let each = 4depth ÷ groups
    a = GroupLinear(Rearrange(h, [N, (groups, width)], [N, groups, width]); out=start * start * each)
    a = Reshape(a, [N, groups, start, start, each])
    a = Rearrange(a, [N, G, Y, X, V], [N, Y, X, (G, V)])
    b = Linear(Dense(Flatten(z); out=2units), out=start * start * 4depth)
    x = SiLU(RMSNorm(a + Reshape(b, [N, start, start, 4depth]); eps=1e-4))
    x = Rearrange(x, [N, Y, X, F], [N, F, Y, X])
    for m in (4, 3, 2) {
        x = ConvNorm(Conv(Resize(x, scale=2), out=m * depth, kernel=5, pad=:same))
    }
    image = Sigmoid(Conv(Resize(x, scale=2), out=channels, kernel=5, pad=:same))
}

layer Head(x: [N, D]; units: int, layers: int, out: int) -> (y: [N, out]) {
    """Hidden layers and a linear one, for the reward, the end, the policy and the value."""
    for _ in 0:layers {
        x = Dense(x; out=units)
    }
    y = Linear(x; out)
}

layer Observe(h: [N, D], z: [N, S, K], action: [N, A], tokens: [N, L], first: [N]; units: int)
    -> (next_h: [N, D], next_z: [N, S, K], logits: [N, S, K]) {
    """One step with a picture. At the first step of an episode the past is cleared."""
    keep = Unsqueeze(1.0 - first, axis=1)
    next_h = SequenceModel(h .* keep, z .* Unsqueeze(keep, axis=2), action .* keep; units)
    logits = Posterior(next_h, tokens; units, codes=S, classes=K)
    next_z = Pick(logits; mix=0.01)
}

layer OneHot(@dtype(:int64) index: [B...]; count: int) -> (y: [B..., count]) {
    """A vector with a 1 at the place `index`."""
    y = Where(Unsqueeze(index, axis=-1) .== arange(count), 1.0, 0.0)
}

# --- models ---

model DreamerV3(image: [N, channels, size, size], @dtype(:int64) last_action: [N], first: [N],
                h: [N, D], z: [N, codes, classes]; units: int = 1024, D: int = 8units,
                codes: int = 32, classes: int = units ÷ 16, actions: int = 18, channels: int = 3,
                size: int = 64)
    -> (action: [N], next_h: [N, D], next_z: [N, codes, classes]) {
    """
    The agent while it plays: it updates its state (h, z) with the last action and the picture
    (0..1) and draws an action from the policy. `first` is 1 at the start of an episode. All sizes
    follow from `units`: 256 for 12M parameters, 1,024 for 200M.
    """
    tokens = Encoder(image; depth=units ÷ 16)
    (next_h, next_z, _) = Observe(h, z, OneHot(last_action; count=actions), tokens, first; units)
    policy = Head(Concat(next_h, Flatten(next_z), axis=1); units, layers=3, out=actions)
    action = ArgMax(Pick(policy); axis=1)
}

model DreamerV3World(images: [N, T, channels, size, size], @dtype(:int64) last_actions: [N, T],
                     first: [N, T], h: [N, D], z: [N, codes, classes]; units: int = 1024,
                     D: int = 8units, codes: int = 32, classes: int = units ÷ 16, bins: int = 255,
                     actions: int = 18, channels: int = 3, size: int = 64)
    -> (again: [N, T, channels, size, size], reward: [N, T], goes_on: [N, T],
        prior: [N, T, codes, classes], posterior: [N, T, codes, classes], next_h: [N, D],
        next_z: [N, codes, classes]) {
    """
    The world model on recorded episodes, as in training: it draws the pictures again, predicts the
    reward and whether the episode goes on, and learns to make `prior` and `posterior` equal.
    """
    tokens = Encoder(Rearrange(images, [N, T, C, H, W], [(N, T), C, H, W]); depth=units ÷ 16)
    tokens = Rearrange(tokens, [(N, T), L], [N, T, L])
    before = OneHot(last_actions; count=actions)
    next_h = h
    next_z = z
    (hs, zs, posterior) = scan (a, x, f) in (before, tokens, first), axis=1 {
        (next_h, next_z, logits) = Observe(next_h, next_z, a, x, f; units)
        yield (next_h, next_z, logits)
    }
    hs = Rearrange(hs, [N, T, V], [(N, T), V])
    zs = Rearrange(zs, [N, T, S, K], [(N, T), S, K])
    both = Concat(hs, Flatten(zs), axis=1)
    again = Decoder(hs, zs; units, depth=units ÷ 16, channels, size)
    again = Rearrange(again, [(N, T), C, H, W], [N, T, C, H, W])
    reward = Rearrange(Expected(Head(both; units, layers=1, out=bins)), [(N, T)], [N, T])
    goes_on = Sigmoid(Reshape(Head(both; units, layers=1, out=1), [N, T]))
    prior = Rearrange(Prior(hs; units, codes, classes), [(N, T), S, K], [N, T, S, K])
}

model DreamerV3Dream(h: [N, D], z: [N, codes, classes]; units: int = 1024, D: int = 8units,
                     codes: int = 32, classes: int = units ÷ 16, bins: int = 255, actions: int = 18,
                     channels: int = 3, size: int = 64, steps: int = 16)
    -> (images: [N, steps, channels, size, size], action: [N, steps], reward: [N, steps],
        goes_on: [N, steps], value: [N, steps]) {
    """
    Imagination, in which policy and value are trained: from a state on without pictures. The first
    of the `steps` states is the given one. The pictures are only for people to look at.
    """
    (hs, zs, action) = scan _ in arange(steps), axis=0 {
        policy = Head(Concat(h, Flatten(z), axis=1); units, layers=3, out=actions)
        choice = Pick(policy)
        yield (h, z, ArgMax(choice; axis=1))
        h = SequenceModel(h, z, choice; units)
        z = Pick(Prior(h; units, codes, classes); mix=0.01)
    }
    hs = Rearrange(hs, [T, N, V], [(N, T), V])
    zs = Rearrange(zs, [T, N, S, K], [(N, T), S, K])
    both = Concat(hs, Flatten(zs), axis=1)
    images = Decoder(hs, zs; units, depth=units ÷ 16, channels, size)
    images = Rearrange(images, [(N, steps), C, H, W], [N, steps, C, H, W])
    action = Rearrange(action, [T, N], [N, T])
    reward = Rearrange(Expected(Head(both; units, layers=1, out=bins)), [(N, steps)], [N, steps])
    goes_on = Sigmoid(Reshape(Head(both; units, layers=1, out=1), [N, steps]))
    value = Rearrange(Expected(Head(both; units, layers=3, out=bins)), [(N, steps)], [N, steps])
}
```

- **Fidelity:** faithful to the released code of V3 for pictures and discrete actions: `DreamerV3`
  is the agent at play, `DreamerV3World` the model on recorded sequences as in training,
  `DreamerV3Dream` the imagination with rewards and values. Left out: the losses, the slowly updated
  copy of the value network, vectors as input and continuous actions.
- **Code and paper:** the paper describes convolutions with stride 2; the released code pools and
  doubles sizes by repetition by default, as here. The policy has no minimum probability in the
  code, although its settings list one.
- **Checked:** against a transcription of the official code, with a checkpoint that others trained
  with this code for Breakout with little data (200M, 4 actions) on 2 recorded sequences of 250
  steps: pictures within 4.4e-6, predicted rewards within 4.3e-4, states within 2e-6 and the same
  random states, also over 16 steps of imagination. With random weights at 12M for gray pictures of
  96x96 and 5 actions the results agree as well.
- **Model:** on these sequences the pictures are drawn with a mean squared error of 5.8e-5, and all
  seven points in them are predicted, with values from 0.5 to 1.0; one step without a point gets
  0.6.
- **Played:** `DreamerV3` with this checkpoint scored 0 to 13 points in 6 games of Breakout; its
  authors report 0 to 6 at the end of training.
- **Names of the sizes:** 200M has 165,967,124 parameters with 18 actions, 12M has 10,498,772. The
  checkpoint for 4 actions has 165,938,438. `DreamerV3` alone needs 100,056,082, `DreamerV3World`
  140,509,187, `DreamerV3Dream` 147,790,100.
- **Atari settings:** the official experiments with 200 million screens use gray pictures of 96x96,
  `channels=1, size=96`.
- **Std ops:** `SiLU`, `RMSNorm`, `Linear`, `Rearrange`, `log`, `Softmax`, `max`,
  `random_uniform_like`, `Where`, `ArgMax`, `arange`, `exp`, `Sum`, `Gather`, `MaxPool`, `Conv`,
  `Concat`, `Flatten`, `Expand`, `Unsqueeze`, `Split`, `Sigmoid`, `Tanh`, `Reshape`, `Resize`.
- **Local layers:** `Dense`, `GroupLinear`, `ConvNorm`, `Pick`, `Expected`, `Encoder`,
  `SequenceModel`, `Prior`, `Posterior`, `Decoder`, `Head`, `Observe`, `OneHot`.
- **ONNX:** exports with `sinnd-onnx`, 172 nodes for `DreamerV3`, 174 for `DreamerV3World` and 151
  for `DreamerV3Dream`. onnxruntime draws the random numbers in the loops of the last two only up to
  opset 21 (`--opset 21`).

## References

- **Paper:** Danijar Hafner, Timothy Lillicrap, Jimmy Ba, Mohammad Norouzi, "Dream to Control:
  Learning Behaviors by Latent Imagination", ICLR 2020. <https://arxiv.org/abs/1912.01603>
- **Paper:** Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap, "Mastering Diverse
  Domains through World Models", 2023. <https://arxiv.org/abs/2301.04104>; as "Mastering diverse
  control tasks through world models", Nature 640, 2025,
  <https://doi.org/10.1038/s41586-025-08744-2>
- **Code:** <https://github.com/danijar/dreamerv3>, <https://github.com/danijar/dreamerv2>,
  <https://github.com/danijar/dreamer>
- **Reference implementation:** the official code in JAX
- **Further reading:** Danijar Hafner et al., "Learning Latent Dynamics for Planning from Pixels",
  ICML 2019, <https://arxiv.org/abs/1811.04551>; Danijar Hafner et al., "Mastering Atari with
  Discrete World Models", ICLR 2021, <https://arxiv.org/abs/2010.02193>; Philipp Wu et al.,
  "DayDreamer: World Models for Physical Robot Learning", CoRL 2022,
  <https://arxiv.org/abs/2206.14176>; Danijar Hafner, Wilson Yan, Timothy Lillicrap, "Training
  Agents Inside of Scalable World Models", 2025, <https://arxiv.org/abs/2509.24527>
