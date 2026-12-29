---
name: World Models
authors: [David Ha, Jürgen Schmidhuber]
organization: [Google Brain, NNAISENSE, IDSIA]
published: 2018-03-27
venue: NeurIPS 2018
field: reinforcement-learning
fields: [generative/video]
tags: [reinforcement-learning, world-model, model-based, vae, lstm, mixture-density, evolution, latent]
parameters:
  Car racing: 4.77M
  Doom: 6.13M
license: MIT
sinnd: faithful
---

# World Models

This agent first learns, without any reward, to compress what it sees and to predict what comes
next. A tiny controller with 867 weights then only has to read these two models. For Doom it is
trained entirely inside the dream of the model and still works in the real game.

## Purpose and applications

A reward says little, so it can train only small networks well. World Models puts nearly all weights
into two networks that learn from pictures alone, and leaves a linear controller for the reward.

The paper shows it on a car race seen from above and on a level of Doom in which the player dodges
fireballs. Its idea of acting in a learned latent space became the basis of [Dreamer](dreamer.md)
and other agents.

## Key innovations

- **Three parts** (§2): V compresses a picture to a vector `z`, M predicts the next `z`, and C
  chooses the action from `z` and the state of M.
- **Training inside the dream** (§4): M also predicts when the player dies, which makes it a
  complete game. C learns there and is then used in the real one.
- **Temperature against cheating**: C finds errors of M and exploits them, for instance movements
  for which no fireball ever appears. More noise in the predictions prevents this.
- **Evolution for the controller**: since C is so small, CMA-ES can train it from the final score
  alone.

## Architecture

Reference variant: the driver of the car.

| Stage | Operation | Output shape |
|---|---|---|
| Picture | colors, 0..1 | `[N, 3, 64, 64]` |
| V, encoder | 4 convolutions of 4x4 with stride 2 and 32, 64, 128 and 256 filters, ReLU | `[N, 1024]` |
| `z` | mean and log variance, one sample | `[N, 32]` |
| C | linear in `z` and the state of M, tanh | `[N, 3]` |
| M | LSTM with 256 cells, reads `z` and the action | `[N, 256]` |
| Next `z` | 5 normal distributions for each of the 32 values | 3 times `[N, 32, 5]` |

C acts on the state that M had after the last step. The decoder of V has four transposed
convolutions; driving does not need it, but it shows what the agent dreams.

**Doom** has 64 values in `z` and 512 cells. M also reads whether a new game starts and predicts
whether it ends. C sees both parts of the LSTM's state and has one output: left, right or stay.

## Features

- **Input:** one picture of 64x64 per step; the memory is in M.
- **Output:** steering, gas and brake, or a single number for Doom.
- **Dreams:** M and the decoder make up a drive or a game on their own.
- **Checkpoints:** V, M and C for both tasks are part of the released code.

## Compute and data

- **Data:** 10,000 runs per task by a random policy.
- **Training:** V and M take less than an hour each on one GPU. C is evolved with 64 candidates that
  play 16 times each; after 1,800 generations the driver reached a mean of 900.46 over 1,024 runs.
- **Car racing**, mean of 100 runs: 906 ± 21. With V alone 632 ± 251, with V and a hidden layer in C
  788 ± 141. DQN had 343 ± 18, A3C 591 ± 45, the best entry of the leaderboard 838 ± 11; 900 counts
  as solved.
- **Doom**, steps survived, trained in the dream with temperature 1.15: 918 ± 546 in the dream,
  1,092 ± 556 in the real game; 750 counts as solved. With temperature 0.1: 2,086 in the dream, 193
  in the real game, less than a random policy with 210.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Doom | 2018 | larger vector and LSTM, M predicts the end of the game; `DoomAgent`, `DoomDream` | — |
| V only | 2018 | C reads `z` alone | — |
| Training in rounds | 2018 | new runs with the current C improve V and M; proposed for harder tasks | — |
| PlaNet | 2018 | one model trained as a whole; plans by trying out sequences of actions | — |
| Dreamer | 2019 | policy and value learn by gradients through the dream | [Dreamer](dreamer.md) |

## Lineage

- **Predecessors:** [VAE](vae.md), [LSTM](lstm.md), mixture density networks, controllers with
  recurrent world models from around 1990.
- **Successors:** PlaNet, [Dreamer](dreamer.md); [MuZero](muzero.md) also plans in a learned model,
  but does not predict pictures.

## Strengths and weaknesses

### Strengths

- Simple parts that are trained one after the other.
- Most of the learning needs no reward.
- First to transfer a policy from its own dream to the real game.

### Weaknesses

- V does not know what matters: it may spend its few values on details and miss important small
  things.
- Data from a random policy only covers what a random policy reaches.
- Evolution works for small controllers only.
- The predictions drift, and the controller exploits their errors.

## SiNND

```sinnd
import std.nn

# --- V: the picture as a vector ---

layer Encoder(frames: [N, 3, 64, 64]; dim: int) -> (z: [N, dim], mean: [N, dim], log_var: [N, dim]) {
    """Four convolutions that halve the size, then a sample from a normal distribution."""
    x = frames
    for filters in (32, 64, 128, 256) {
        x = ReLU(Conv(x, out=filters, kernel=4, stride=2))
    }
    x = Flatten(x)
    mean = Linear(x, out=dim)
    log_var = Linear(x, out=dim)
    z = mean + exp(log_var / 2) .* random_normal_like(mean)
}

layer Decoder(z: [N, D]) -> (frames: [N, 3, 64, 64]) {
    """Four transposed convolutions from one place with 1,024 values to the picture."""
    x = Reshape(Linear(z, out=1024), [N, 1024, 1, 1])
    x = ReLU(ConvTranspose(x, out=128, kernel=5, stride=2))
    x = ReLU(ConvTranspose(x, out=64, kernel=5, stride=2))
    x = ReLU(ConvTranspose(x, out=32, kernel=6, stride=2))
    frames = Sigmoid(ConvTranspose(x, out=3, kernel=6, stride=2))
}

# --- M: the future ---

layer Mixture(y: [N, V]; dim: int, mixtures: int)
    -> (log_weight: [N, dim, mixtures], mean: [N, dim, mixtures], log_dev: [N, dim, mixtures]) {
    """For every value of the next vector the weights, means and deviations of five normal ones."""
    let each = 3mixtures
    x = Rearrange(y, [N, (dim, each)], [N, dim, each])
    (weight, mean, log_dev) = Split(x, (mixtures, mixtures, mixtures), axis=2)
    log_weight = LogSoftmax(weight)
}

layer Draw(log_weight: [N, D, M], mean: [N, D, M], log_dev: [N, D, M]; temperature: float)
    -> (z: [N, D]) {
    """
    A sample from the mixtures. A higher `temperature` makes the choice of the mixture and the noise
    more random, so that the dream is harder to exploit.
    """
    gumbel = -log(-log(max(random_uniform_like(log_weight), 1e-30)))
    choice = ArgMax(log_weight / temperature + gumbel; axis=2, keepdims=true)
    middle = Squeeze(GatherElements(mean, choice; axis=2), axis=2)
    width = exp(Squeeze(GatherElements(log_dev, choice; axis=2), axis=2))
    z = middle + sqrt(temperature) * width .* random_normal_like(middle)
}

# --- C: the action ---

layer CarController(x: [N, D]) -> (action: [N, 3]) {
    """One linear layer for steering (-1..1), gas (0..1) and brake (0..1)."""
    y = Tanh(Linear(x, out=3))
    action = Stack(y[:, 0], (y[:, 1] + 1) / 2, max(y[:, 2], 0); axis=1)
}

# --- car racing ---

model CarAgent(frames: [N, 3, 64, 64], h: [N, cells], c: [N, cells]; dim: int = 32,
               cells: int = 256, mixtures: int = 5)
    -> (action: [N, 3], next_h: [N, cells], next_c: [N, cells], z: [N, dim],
        log_weight: [N, dim, mixtures], mean: [N, dim, mixtures], log_dev: [N, dim, mixtures]) {
    """
    One step of the driver: V sees the picture (0..1), C acts on what V and M know, and M takes note
    of both. The mixtures predict the next `z`; driving does not need them.
    """
    (z, _, _) = Encoder(frames; dim)
    action = CarController(Concat(z, h, axis=1))
    (next_h, next_c) = LSTMCell(Concat(z, action, axis=1), h, c; hidden=cells)
    (log_weight, mean, log_dev) = Mixture(Linear(next_h, out=3 * mixtures * dim); dim, mixtures)
}

model CarDream(z: [N, dim]; dim: int = 32, cells: int = 256, mixtures: int = 5, steps: int = 100,
               temperature: float = 0.7) -> (frames: [N, steps, 3, 64, 64], actions: [N, steps, 3]) {
    """
    The driver on a road that M makes up: `z` is the first picture as a vector, the next ones are
    drawn from the predictions. V turns them into pictures.
    """
    h = zeros([N, cells])
    c = zeros([N, cells])
    (dream, actions) = scan _ in arange(steps), axis=0 {
        action = CarController(Concat(z, h, axis=1))
        yield (z, action)
        (h, c) = LSTMCell(Concat(z, action, axis=1), h, c; hidden=cells)
        (log_weight, mean, log_dev) = Mixture(Linear(h, out=3 * mixtures * dim); dim, mixtures)
        z = Draw(log_weight, mean, log_dev; temperature)
    }
    frames = Decoder(Rearrange(dream, [T, N, D], [(N, T), D]))
    frames = Rearrange(frames, [(N, T), C, H, W], [N, T, C, H, W])
    actions = Rearrange(actions, [T, N, A], [N, T, A])
}

model CarPictures(frames: [N, 3, 64, 64]; dim: int = 32)
    -> (again: [N, 3, 64, 64], mean: [N, dim], log_var: [N, dim]) {
    """V as it is trained: a variational autoencoder that has to draw the picture again."""
    (z, mean, log_var) = Encoder(frames; dim)
    again = Decoder(z)
}

# --- Doom ---

layer DoomMemory(z: [N, D], action: [N], new: [N], h: [N, H], c: [N, H])
    -> (next_h: [N, H], next_c: [N, H]) {
    """M for Doom also reads whether a new game starts, which clears its state."""
    keep = Unsqueeze(1.0 - new, axis=1)
    x = Concat(z, Unsqueeze(action, axis=1), Unsqueeze(new, axis=1), axis=1)
    (next_h, next_c) = LSTMCell(x, h .* keep, c .* keep; hidden=H)
}

layer DoomController(z: [N, D], c: [N, H], h: [N, H]) -> (action: [N]) {
    """One linear layer without bias: go left below -1/3, right above 1/3."""
    action = Tanh(Squeeze(Linear(Concat(z, c, h, axis=1), out=1, use_bias=false), axis=1))
}

model DoomAgent(frames: [N, 3, 64, 64], new: [N], h: [N, cells], c: [N, cells]; dim: int = 64,
                cells: int = 512) -> (action: [N], next_h: [N, cells], next_c: [N, cells]) {
    """One step in the real game: dodge the fireballs. `new` is 1 for the first picture of a game."""
    (z, _, _) = Encoder(frames; dim)
    action = DoomController(z, c, h)
    (next_h, next_c) = DoomMemory(z, action, new, h, c)
}

model DoomDream(z: [N, dim]; dim: int = 64, cells: int = 512, mixtures: int = 5, steps: int = 2100,
                temperature: float = 1.15) -> (score: [N], dream: [N, steps, dim]) {
    """
    The game as M imagines it, in which C is trained. M predicts the next picture and whether the
    player dies; `score` is the number of steps survived.
    """
    h = zeros([N, cells])
    c = zeros([N, cells])
    new = ones([N])
    alive = ones([N])
    (dream, survived) = scan _ in arange(steps), axis=0 {
        yield (z, alive)
        action = DoomController(z, c, h)
        (h, c) = DoomMemory(z, action, new, h, c)
        y = Linear(h, out=1 + 3 * mixtures * dim)
        (log_weight, mean, log_dev) = Mixture(y[:, 1:end]; dim, mixtures)
        z = Draw(log_weight, mean, log_dev; temperature)
        new = Where(y[:, 0] .> 0, 1.0, 0.0)
        alive = alive .* (1.0 - new)
    }
    score = Sum(survived, axes=0)
    dream = Rearrange(dream, [T, N, D], [N, T, D])
}
```

- **Fidelity:** faithful to the released code: `CarAgent` and `DoomAgent` for one step in the real
  game, `CarDream` and `DoomDream` for the dreams, `CarPictures` for V with its decoder, for Doom
  with `dim=64`. Left out: training.
- **Checked:** with the released weights of both tasks against a transcription of the code.
  `CarAgent` on pictures of the game agrees within 2.9e-6, `CarPictures` within 4.3e-6, `DoomAgent`
  within 2.8e-6, both dreams with fixed random numbers over 40 and 50 steps within 7.9e-6.
- **Driven:** the released agent scored 791 on average on 15 tracks of the current game
  (`CarRacing-v3` of Gymnasium; 602 to 906), whose version differs from that of the paper.
- **Dreamed:** in `DoomDream` the released controller survives 940 ± 596 steps at temperature 1.15
  and 2,088 at 0.1, close to the scores in the paper.
- **Pictures of the car:** the released code turns the pictures into bytes in an unusual way, which
  in the end lowers every value by one and turns 0 into 255. The released weights expect such
  pictures.
- **LSTM:** the official cells add 1 to the bias of the forget gate; with their weights this has to
  be added to `bias_ih`. The cells here have a second bias.
- **Parameters:** 4,348,547 for V, 422,368 for M and 867 for C, for Doom 4,446,915, 1,678,785 and
  1,088, as in the paper. The models here hold the parts they use, and the second bias of the LSTM
  adds 1,024 or 2,048: 1,180,003 for `CarAgent`, 4,017,062 for `CarDream`, 2,010,272 for
  `DoomAgent`, 1,681,921 for `DoomDream`.
- **Std ops:** `ReLU`, `Conv`, `Flatten`, `Linear`, `exp`, `random_normal_like`, `Reshape`,
  `ConvTranspose`, `Sigmoid`, `Rearrange`, `Split`, `LogSoftmax`, `log`, `max`,
  `random_uniform_like`, `ArgMax`, `Squeeze`, `GatherElements`, `sqrt`, `Tanh`, `Stack`, `Concat`,
  `LSTMCell`, `zeros`, `arange`, `Unsqueeze`, `ones`, `Where`, `Sum`.
- **Local layers:** `Encoder`, `Decoder`, `Mixture`, `Draw`, `CarController`, `DoomMemory`,
  `DoomController`.
- **ONNX:** exports with `sinnd-onnx`, 75 nodes for `CarAgent`, 35 for `CarDream` and `CarPictures`,
  55 for `DoomAgent` and 16 for `DoomDream`. onnxruntime draws the random numbers of the dreams only
  up to opset 21 (`--opset 21`).

## References

- **Paper:** David Ha, Jürgen Schmidhuber, "World Models", 2018. <https://arxiv.org/abs/1803.10122>;
  shorter version "Recurrent World Models Facilitate Policy Evolution", NeurIPS 2018,
  <https://arxiv.org/abs/1809.01999>
- **Code:** <https://github.com/hardmaru/WorldModelsExperiments>
- **Reference implementation:** the same repository, with weights for both tasks
