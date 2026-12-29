---
name: Asynchronous Advantage Actor-Critic
aliases: [A3C, A2C, Advantage actor-critic]
authors: [Volodymyr Mnih, Adrià Puigdomènech Badia, Mehdi Mirza, Alex Graves, Timothy P. Lillicrap, et al.]
organization: [Google DeepMind, Montreal Institute for Learning Algorithms]
published: 2016-02-04
venue: ICML 2016
field: reinforcement-learning
tags: [reinforcement-learning, actor-critic, policy-gradient, atari, lstm, cnn, continuous-control, asynchronous]
parameters:
  A3C (18 actions): 681K
  A3C-LSTM (18 actions): 1.21M
  A2C (18 actions): 1.69M
compute:
  A3C (18 actions): 2.97 MMACs @ 4x84²
license: none (no official code); MIT (async-rl, Stable-Baselines3)
sinnd: faithful
---

# Asynchronous Advantage Actor-Critic

A3C trains one network with two outputs, a policy and an estimate of the value, from many copies of
the game that run in parallel. It needs neither a replay memory nor a GPU and also works with
continuous actions and recurrent networks.

## Purpose and applications

[DQN](dqn.md) needs a replay memory to break up the correlation between successive steps, which
costs memory and restricts it to off-policy methods. A3C gets varied data in another way: 16 threads
play their own game each, and all update the same weights.

It was the standard for games, mazes and simulated robots until PPO, which keeps its network and its
parallel games. Its synchronous form A2C is part of most libraries.

## Key innovations

- **Parallel actors instead of replay** (§4): the threads are at different places of the game, so
  the updates are varied enough for methods that learn from their own play only.
- **Advantage over several steps**: after 5 steps the rewards and the value of the last state give a
  return for each of them; the policy is pushed by the difference to the estimated value.
- **Shared network**: policy and value differ in the last layer only.
- **Entropy bonus**: a reward for undecided policies keeps the agent from settling on one action too
  early.

## Architecture

Reference variant: the feed-forward agent for Atari games.

| Stage | Operation | Output shape |
|---|---|---|
| State | last four steps in gray, as in DQN | `[N, 4, 84, 84]` |
| Convolution 1 | 16 filters of 8x8, stride 4, ReLU | `[N, 16, 20, 20]` |
| Convolution 2 | 32 filters of 4x4, stride 2, ReLU | `[N, 32, 9, 9]` |
| Hidden layer | 256 units, ReLU | `[N, 256]` |
| Policy | linear, softmax; the action is drawn from it | `[N, actions]` |
| Value | linear | `[N]` |

**A3C-LSTM** has 256 LSTM cells after the hidden layer, whose output goes to both heads.

**Continuous control** reads joint positions and velocities: a hidden layer of 200 units and 128
LSTM cells, separately for policy and value. The policy is a normal distribution with a mean for
each action and a common variance, which comes from a softplus.

## Features

- **Input:** screens, or numbers that describe the state of a robot.
- **Output:** a random action; the value is needed for training only.
- **On-policy:** every step is used once, right after it was played.
- **Hardware:** 16 CPU cores of one machine, no GPU.
- **Checkpoints:** none by the authors; there are networks trained by others.

## Compute and data

- **Training:** 16 threads, an update every 5 steps, a discount of 0.99, an entropy weight of 0.01,
  RMSProp with shared statistics and a falling learning rate.
- **Results on 57 games** with human starts, mean / median in percent of a human tester: 344.1 /
  68.2% after 1 day, 496.8 / 116.6% after 4 days, with LSTM 623.0 / 112.6% after 4 days. DQN has
  121.9 / 47.5% after 8 days on a GPU, Dueling DQN 343.8 / 117.1%.
- **Threads:** 16 threads reach a given score 12.5 times as fast as one. One-step Q-learning gains
  more, 24.1 times, since it also needs less data then.
- **Continuous control:** good solutions in less than 24 hours, mostly within a few hours.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Asynchronous Q-learning, Sarsa | 2016 | the same threads for methods that learn values, one or several steps | — |
| GA3C | 2016 | a GPU evaluates the network for all threads | — |
| UNREAL | 2016 | additional tasks such as controlling pixels and predicting rewards | — |
| A2C | 2017 | all games step at the same time, one update for all; often with the larger network of DQN, `nature=true` | — |
| PPO | 2017 | limits the change of the policy per update, so data can be used several times | — |
| IMPALA | 2018 | actors send their steps to a learner, which corrects for the outdated policy | [IMPALA](impala.md) |

## Lineage

- **Predecessors:** [DQN](dqn.md), actor-critic methods, Gorila (DQN on many machines), Hogwild!,
  [LSTM](lstm.md).
- **Successors:** A2C, PPO, [IMPALA](impala.md).

## Strengths and weaknesses

### Strengths

- Good results within a day on an ordinary computer.
- Works with discrete and continuous actions and with recurrent networks.
- No replay memory.

### Weaknesses

- Uses each step only once and needs hundreds of millions of screens.
- Threads work with outdated weights, and runs cannot be repeated exactly; A2C avoids both.
- Large updates can ruin the policy, which PPO prevents.

## SiNND

```sinnd
import std.nn

layer Torso(frames: [N, 4, 84, 84]; nature: bool = false) -> (x: [N, D]) {
    """
    The layers policy and value share: the network of the first DQN paper, 16 and 32 filters and
    256 units, or with `nature` that of the later one, 32, 64 and 64 filters and 512 units.
    """
    let D = ifelse(nature, 512, 256)
    if nature {
        x = ReLU(Conv(frames, out=32, kernel=8, stride=4))
        x = ReLU(Conv(x, out=64, kernel=4, stride=2))
        x = ReLU(Conv(x, out=64, kernel=3))
    } else {
        x = ReLU(Conv(frames, out=16, kernel=8, stride=4))
        x = ReLU(Conv(x, out=32, kernel=4, stride=2))
    }
    x = ReLU(Linear(Flatten(x), out=D))
}

layer Heads(x: [B..., D]; actions: int)
    -> (action: [B...], log_probs: [B..., actions], value: [B...]) {
    """
    Policy and value, both linear in the shared features. The action is drawn from the policy: the
    largest log probability after adding noise with a Gumbel distribution.
    """
    log_probs = LogSoftmax(Linear(x, out=actions))
    value = Squeeze(Linear(x, out=1), axis=-1)
    noise = -log(-log(max(random_uniform_like(log_probs), 1e-30)))
    action = ArgMax(log_probs + noise; axis=-1)
}

model A3C(frames: [N, 4, 84, 84]; actions: int = 18, nature: bool = false)
    -> (action: [N], log_probs: [N, actions], value: [N]) {
    """
    Feed-forward agent for Atari games. `frames` holds the last four steps as in DQN; `value` is
    the expected return, which only training needs.
    """
    (action, log_probs, value) = Heads(Torso(frames; nature); actions)
}

model A3CLSTM(frames: [N, T, 4, 84, 84], h: [N, D], c: [N, D]; D: int = 256, actions: int = 18)
    -> (action: [N, T], log_probs: [N, T, actions], value: [N, T], next_h: [N, D], next_c: [N, D]) {
    """
    Recurrent agent for Atari games: 256 LSTM cells after the last hidden layer. It reads `T` steps
    of one episode; the state `h`, `c` starts with zeros and is passed on.
    """
    x = Torso(Rearrange(frames, [N, T, C, H, W], [(N, T), C, H, W]))
    (x, next_h, next_c) = LSTM(Rearrange(x, [(N, T), D], [N, T, D]), h, c; hidden=D)
    (action, log_probs, value) = Heads(x; actions)
}

layer Reader(x: [N, T, I]; hidden: int, cells: int) -> (y: [N, T, cells]) {
    """One hidden layer and an LSTM, from the start of the episode on."""
    (y, _, _) = LSTM(ReLU(Linear(x, out=hidden)); hidden=cells)
}

model A3CContinuous(observations: [N, T, I]; I: int = 17, actions: int = 6, hidden: int = 200,
                    cells: int = 128)
    -> (action: [N, T, actions], mean: [N, T, actions], variance: [N, T], value: [N, T]) {
    """
    Agent for continuous control: the policy is a normal distribution with a mean per action and one
    variance for all. Policy and value share no weights. `observations` are joint positions and
    velocities; the defaults fit the half cheetah.
    """
    x = Reader(observations; hidden, cells)
    mean = Linear(x, out=actions)
    spread = Softplus(Linear(x, out=1))
    action = mean + sqrt(spread) .* random_normal_like(mean)
    variance = Squeeze(spread, axis=-1)
    value = Squeeze(Linear(Reader(observations; hidden, cells), out=1), axis=-1)
}
```

- **Fidelity:** faithful. `A3C`, `A3CLSTM` and `A3CContinuous` follow sections 8 and 9 of the
  supplement. Left out: training, and the agent that controls robots from pixels, whose convolutions
  are not described.
- **Which network:** the supplement gives 16 and 32 filters and 256 units for the experiments on
  five games. For the results on 57 games the paper only names the architecture of the Nature paper;
  IMPALA also describes the network of A3C as one with three convolutions. `nature=true` is that
  one.
- **Checked:** with released weights and screens of the games: async-rl's A3C for Breakout within
  9.5e-6 and A3C-LSTM for Space Invaders within 1.1e-5, Stable-Baselines3's A2C for Pong within
  3.3e-6, each against a transcription of the code; `A3CContinuous` with random weights against
  PyTorch within 9.5e-7.
- **Played:** through the export, 4 games each: Breakout 33 to 713 points, Space Invaders 600 to
  3,035, Pong 12 to 19 (21 is the maximum).
- **LSTM:** the paper does not say how its cells are built. Those here have two biases per gate as
  in PyTorch, 1,024 numbers more than with one.
- **Parameters:** 681,027 for `A3C` (1,693,875 with `nature=true`), 1,207,363 for `A3CLSTM`, 346,152
  for `A3CContinuous`.
- **Std ops:** `ReLU`, `Conv`, `Linear`, `Flatten`, `LogSoftmax`, `Squeeze`, `log`, `max`,
  `random_uniform_like`, `ArgMax`, `Rearrange`, `LSTM`, `Softplus`, `sqrt`, `random_normal_like`.
- **Local layers:** `Torso`, `Heads`, `Reader`.
- **ONNX:** exports with `sinnd-onnx`, 24 nodes for `A3C`, 59 for `A3CLSTM` and 63 for
  `A3CContinuous`.

## References

- **Paper:** Volodymyr Mnih, Adrià Puigdomènech Badia, Mehdi Mirza, Alex Graves, Timothy P.
  Lillicrap, Tim Harley, David Silver, Koray Kavukcuoglu, "Asynchronous Methods for Deep
  Reinforcement Learning", ICML 2016. <https://arxiv.org/abs/1602.01783>
- **Code:** no official release. async-rl, with trained networks,
  <https://github.com/muupan/async-rl>
- **Reference implementation:** Stable-Baselines3 `A2C`,
  <https://github.com/DLR-RM/stable-baselines3>; OpenAI Baselines,
  <https://github.com/openai/baselines>
- **Further reading:** Mohammad Babaeizadeh et al., "Reinforcement Learning through Asynchronous
  Advantage Actor-Critic on a GPU", ICLR 2017, <https://arxiv.org/abs/1611.06256>; Max Jaderberg et
  al., "Reinforcement Learning with Unsupervised Auxiliary Tasks", 2016,
  <https://arxiv.org/abs/1611.05397>; John Schulman et al., "Proximal Policy Optimization
  Algorithms", 2017, <https://arxiv.org/abs/1707.06347>
