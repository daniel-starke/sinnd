---
name: Deep Q-network
aliases: [DQN, Deep Q-learning]
authors: [Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Alex Graves, Ioannis Antonoglou, et al.]
organization: [DeepMind]
published: 2013-12-19
venue: Nature 2015
field: reinforcement-learning
tags: [reinforcement-learning, q-learning, value-based, atari, cnn, experience-replay, dueling, distributional]
parameters:
  DQN (18 actions): 1.69M
  Dueling DQN (18 actions): 3.30M
  Rainbow (18 actions): 3.79M
compute:
  DQN (18 actions): 9.35 MMACs @ 4x84²
license: academic use only (official code); MIT (Stable-Baselines3, CleanRL)
sinnd: faithful
---

# Deep Q-network

DQN plays Atari games from the pixels of the screen. A small convolutional network estimates for
every action how much reward will follow, and the agent takes the action with the largest estimate.
It made deep networks work with Q-learning.

## Purpose and applications

Q-learning with neural networks used to be unstable: successive screens are almost equal, and every
update also moves the targets of the next one. DQN solves this well enough to learn 49 games with
the same network and the same settings, one network per game.

It is the usual baseline for tasks with a small set of actions. Its successors, up to Rainbow,
change the target, the replay or the last layers and keep the convolutions.

## Key innovations

- **Experience replay**: the last million steps are stored and training draws from them at random,
  which breaks up the correlation between successive screens and uses every step several times.
- **Target network** (2015): the targets come from a copy of the network that is renewed every
  10,000 updates only.
- **All actions at once**: the network reads the state and has one output per action, so choosing an
  action takes a single pass.
- **One setting for all games**: rewards are clipped to -1..1 and so are the errors, which makes the
  same learning rate fit all games.

## Architecture

Reference variant: the network of the Nature paper.

| Stage | Operation | Output shape |
|---|---|---|
| Screens | last two screens of the last four steps, 0..255 | `[N, 4, 2, 210, 160, 3]` |
| State | larger value of the two screens, luminance, shrunk to 84x84 | `[N, 4, 84, 84]` |
| Convolution 1 | 32 filters of 8x8, stride 4, ReLU | `[N, 32, 20, 20]` |
| Convolution 2 | 64 filters of 4x4, stride 2, ReLU | `[N, 64, 9, 9]` |
| Convolution 3 | 64 filters of 3x3, ReLU | `[N, 64, 7, 7]` |
| Hidden layer | 512 units, ReLU | `[N, 512]` |
| Output | one value per action | `[N, actions]` |

An action is held for four screens. The Atari console shows some objects only on every other screen,
which is why two are combined. In play the agent takes a random action in 5% of the steps.

**Dueling DQN** replaces the hidden layer by two streams of 512 units each. One predicts the value
of the state, the other the advantage of every action; the mean of the advantages is subtracted.

**Rainbow** also has two streams, but predicts the probabilities of 51 returns between -10 and 10
for every action instead of the mean return. Its linear layers are noisy: in training each weight
gets a random part of learned size, which replaces the random actions.

## Features

- **Input:** the last four steps in gray; there is no memory beyond them.
- **Output:** the expected discounted reward for each of up to 18 actions of a joystick.
- **Off-policy:** it learns from the play of older versions of itself.
- **Checkpoints:** none by the authors; Stable-Baselines3 and CleanRL have trained networks for many
  games.

## Compute and data

- **Data:** 50 million steps per game, about 38 days of play; a replay memory of 1 million steps; 49
  games. The first paper used 10 million steps and 7 games.
- **Training:** RMSProp with minibatches of 32, a discount of 0.99, random actions falling from 100
  to 10% over the first million steps.
- **Results on 49 games**, in percent of a human tester's score: median 93.5%, mean 241.1%; at least
  75% in 29 games. With Double DQN 114.7 and 330.3%.
- **Results on 57 games**, starting with random waiting, median / mean: DQN 79 / 228%, Double DQN
  118 / 307%, Dueling 151 / 373%, C51 178 / 701%, QR-DQN 211 / 915%, IQN 218 / 1,019%. Rainbow has a
  median of 223%.
- **Speed:** Rainbow reaches the median of DQN after 7 million screens, less than 10 hours on one
  GPU; 200 million take about 10 days.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DQN of the first paper | 2013 | 16 and 32 filters, 256 units, no target network | — |
| Double DQN | 2015 | the network picks the next action, its older copy rates it; same network | — |
| Prioritized replay | 2015 | draws steps with large errors more often | — |
| Dueling DQN | 2015 | streams for value and advantages; `DuelingDQN` | — |
| Noisy Nets | 2017 | learned noise on the weights instead of random actions | — |
| C51 | 2017 | probabilities of 51 returns per action | — |
| Rainbow | 2017 | all of the above and returns over 3 steps; `Rainbow` | — |
| QR-DQN | 2017 | predicts 200 quantiles of the return per action | — |
| IQN | 2018 | predicts any quantile, which is an input of the network | — |
| IMPALA network | 2018 | residual blocks instead of three convolutions, a common replacement | [IMPALA](impala.md) |

## Lineage

- **Predecessors:** Q-learning, TD-Gammon, [LeNet](lenet.md) and other convolutional networks.
- **Successors:** [A3C](a3c.md), [AlphaZero](alphazero.md), [IMPALA](impala.md),
  [MuZero](muzero.md).

## Strengths and weaknesses

### Strengths

- Learns from pixels and score alone, with the same settings for all games.
- Learns from stored experience, also from that of other agents.
- Small and fast: 1.7M parameters, one pass per action.

### Weaknesses

- Needs weeks of play for a game a person learns in minutes, and a new network for every game.
- Only for a small set of discrete actions.
- The maximum in the target makes the estimates too high; Double DQN reduces this.
- Without a memory it fails in games that need planning far ahead, such as Montezuma's Revenge.

## SiNND

```sinnd
import std.nn

# --- from the screen to the state ---

layer ShrinkWeights(; from: int, to: int) -> (w: [to, from]) {
    """Share of each of `from` pixels in each of `to` larger ones that cover the same line."""
    let scale = 1.0 * from / to
    start = Unsqueeze(arange(to, step=1.0) * scale, axis=1)
    pixel = arange(from, step=1.0)
    w = max(min(start + scale, pixel + 1.0) - max(start, pixel), 0.0) / scale
}

layer AtariState(screens: [N, T, 2, H, W, 3]; size: int = 84) -> (frames: [N, T, size, size]) {
    """
    The preprocessing φ of the paper, for `T` steps with the last two screens of each: the larger
    value per color (the console draws some objects only on every other screen), then luminance,
    then the mean over the area of each of the `size` x `size` pixels, in 0..1.
    """
    gray = Max(screens, axes=2) / 255.0 * const((0.299, 0.587, 0.114))
    across = ShrinkWeights(; from=W, to=size)()
    frames = ShrinkWeights(; from=H, to=size)() * gray * across'
}

# --- networks ---

layer Torso(frames: [N, 4, 84, 84]; pad: int = 0) -> (x: [N, 3136]) {
    """Three convolutions; the last one leaves 64 maps of 7x7."""
    x = ReLU(Conv(frames; out=32, kernel=8, stride=4, pad))
    x = ReLU(Conv(x, out=64, kernel=4, stride=2))
    x = Flatten(ReLU(Conv(x, out=64, kernel=3)))
}

layer QNetwork(frames: [N, 4, 84, 84]; actions: int, hidden: int, pad: int) -> (q: [N, actions]) {
    """One value per action from a single pass."""
    q = Linear(ReLU(Linear(Torso(frames; pad), out=hidden)), out=actions)
}

layer NoisyLinear(x: [N, I]; out: int, noise: bool = false) -> (y: [N, out]) {
    """
    Linear layer of Noisy Nets. With `noise`, every weight gets a random part of learned size, made
    from one random number per input and one per output; without it only the means are used.
    """
    param weight: [I, out]
    param bias: [out]
    if noise {
        param weight_scale: [I, out]
        param bias_scale: [out]
        rows = random_normal([I, 1])
        cols = random_normal([out])
        rows = sign(rows) .* sqrt(abs(rows))
        cols = sign(cols) .* sqrt(abs(cols))
        y = x * (weight + weight_scale .* rows .* cols) .+ (bias + bias_scale .* cols)
    } else {
        y = x * weight .+ bias
    }
}

layer Dueling(x: [N, D]; actions: int, atoms: int = 1, hidden: int = 512, noise: bool = false)
    -> (y: [N, actions, atoms]) {
    """
    Two streams with a hidden layer each: the value of the state and the advantage of every
    action, whose mean over the actions is removed (Wang et al., Eq. 9).
    """
    value = NoisyLinear(ReLU(NoisyLinear(x; out=hidden, noise)); out=atoms, noise)
    advantage = NoisyLinear(ReLU(NoisyLinear(x; out=hidden, noise)); out=actions * atoms, noise)
    advantage = Rearrange(advantage, [N, (actions, atoms)], [N, actions, atoms])
    y = Unsqueeze(value, axis=1) .+ (advantage .- Mean(advantage, axes=1, keepdims=true))
}

# --- models ---

model DQN(frames: [N, 4, 84, 84]; actions: int = 18, hidden: int = 512, pad: int = 1)
    -> (q: [N, actions]) {
    """
    The network of the Nature paper. `frames` holds the last four steps, see `AtariState`. The
    released code pads the screen by one pixel, which the paper does not mention; most later
    implementations do not (`pad=0`).
    """
    q = QNetwork(frames; actions, hidden, pad)
}

model DQNAgent(screens: [N, 4, 2, 210, 160, 3]; actions: int = 18, hidden: int = 512, pad: int = 1,
               epsilon: float = 0.05) -> (action: [N], q: [N, actions]) {
    """
    From the colors of the screen (0..255) to the action: the best one, or with the probability
    `epsilon` any one. The action is repeated for the next four screens.
    """
    q = QNetwork(AtariState(screens); actions, hidden, pad)
    any_action = ArgMax(random_uniform_like(q); axis=1)
    action = Where(random_uniform_like(q[:, 0]) .< epsilon, any_action, ArgMax(q; axis=1))
}

model DuelingDQN(frames: [N, 4, 84, 84]; actions: int = 18) -> (q: [N, actions]) {
    """DQN with a stream for the value of the state and one for the advantages of the actions."""
    q = Squeeze(Dueling(Torso(frames); actions), axis=2)
}

model Rainbow(frames: [N, 4, 84, 84]; actions: int = 18, atoms: int = 51, low: float = -10.0,
              high: float = 10.0, noise: bool = false)
    -> (action: [N], q: [N, actions], probs: [N, actions, atoms]) {
    """
    Rainbow predicts the probability of `atoms` returns between `low` and `high` for every action
    and takes the action with the largest mean. `noise` replaces random actions in training.
    """
    probs = Softmax(Dueling(Torso(frames); actions, atoms, noise))
    returns = low + arange(atoms, step=1.0) * ((high - low) / (atoms - 1))
    q = probs * returns
    action = ArgMax(q; axis=1)
}
```

- **Fidelity:** faithful. `DQN` is the network of the Nature paper, `DQNAgent` the whole path from
  the screen to the action, with 5% random actions. `DuelingDQN` and `Rainbow` follow their papers.
  Left out: training, and the later variants QR-DQN and IQN.
- **Padding:** the released Lua code pads the screen by one pixel before the first convolution,
  which the paper does not mention and most later code does not do. The sizes stay the same. `DQN`
  has this padding; `pad=0` removes it.
- **Checked:** with released weights and screens of the games, against transcriptions of the codes:
  DQN for Pong (Stable-Baselines3) within 1.4e-6, Rainbow for Breakout (CleanRL) within 7.6e-7, with
  noise on and off; `DuelingDQN` with random weights within 1.3e-6. The shrinking of the screen
  gives the same values as that of Torch within 2.8e-5.
- **Played:** `DQNAgent` with the weights for Pong won 21:0 in each of 3 games, from the raw screens
  on.
- **Noise:** `noise=true` turns on the random part of the weights in `Rainbow` and doubles the
  parameters of its linear layers (7.50M in all). The noise is drawn once per call.
- **Parameters:** 1,693,362 for `DQN`, 3,300,019 for `DuelingDQN` and 3,787,369 for `Rainbow`. Each
  action adds 513 to DQN.
- **Std ops:** `Unsqueeze`, `arange`, `max`, `min`, `Max`, `const`, `ReLU`, `Conv`, `Flatten`,
  `Linear`, `random_normal`, `sign`, `sqrt`, `abs`, `Rearrange`, `Mean`, `ArgMax`,
  `random_uniform_like`, `Where`, `Squeeze`, `Softmax`.
- **Local layers:** `ShrinkWeights`, `AtariState`, `Torso`, `QNetwork`, `NoisyLinear`, `Dueling`.
- **ONNX:** exports with `sinnd-onnx`, 12 nodes for `DQN`, 61 for `DQNAgent`, 30 for `DuelingDQN`
  and 39 for `Rainbow`.

## References

- **Paper:** Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Alex Graves, Ioannis Antonoglou, Daan
  Wierstra, Martin Riedmiller, "Playing Atari with Deep Reinforcement Learning", NIPS Deep Learning
  Workshop 2013. <https://arxiv.org/abs/1312.5602>
- **Paper:** Volodymyr Mnih et al., "Human-level control through deep reinforcement learning",
  Nature 518, 2015. <https://doi.org/10.1038/nature14236>
- **Code:** <https://github.com/google-deepmind/dqn>
- **Reference implementation:** Stable-Baselines3, <https://github.com/DLR-RM/stable-baselines3>;
  CleanRL, <https://github.com/vwxyzjn/cleanrl>; Dopamine, <https://github.com/google/dopamine>
- **Further reading:** Hado van Hasselt, Arthur Guez, David Silver, "Deep Reinforcement Learning
  with Double Q-learning", AAAI 2016, <https://arxiv.org/abs/1509.06461>; Tom Schaul et al.,
  "Prioritized Experience Replay", ICLR 2016, <https://arxiv.org/abs/1511.05952>; Ziyu Wang et al.,
  "Dueling Network Architectures for Deep Reinforcement Learning", ICML 2016,
  <https://arxiv.org/abs/1511.06581>; Meire Fortunato et al., "Noisy Networks for Exploration", ICLR
  2018, <https://arxiv.org/abs/1706.10295>; Marc G. Bellemare, Will Dabney, Rémi Munos, "A
  Distributional Perspective on Reinforcement Learning", ICML 2017,
  <https://arxiv.org/abs/1707.06887>; Matteo Hessel et al., "Rainbow: Combining Improvements in Deep
  Reinforcement Learning", AAAI 2018, <https://arxiv.org/abs/1710.02298>; Will Dabney et al.,
  "Distributional Reinforcement Learning with Quantile Regression", AAAI 2018,
  <https://arxiv.org/abs/1710.10044>; Will Dabney et al., "Implicit Quantile Networks for
  Distributional Reinforcement Learning", ICML 2018, <https://arxiv.org/abs/1806.06923>
