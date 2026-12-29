---
name: IMPALA
aliases: [Importance Weighted Actor-Learner Architecture, IMPALA-CNN]
authors: [Lasse Espeholt, Hubert Soyer, Remi Munos, Karen Simonyan, Volodymir Mnih, et al.]
organization: [DeepMind]
published: 2018-02-05
venue: ICML 2018
field: reinforcement-learning
tags: [reinforcement-learning, actor-critic, distributed, off-policy, v-trace, cnn, resnet, lstm, atari, multi-task]
parameters:
  IMPALA deep (DMLab): 1.63M
  IMPALA shallow (DMLab): 1.23M
  IMPALA deep (Atari): 1.09M
license: Apache-2.0
sinnd: faithful
---

# IMPALA

IMPALA separates playing from learning: hundreds of actors send their steps to a learner on a GPU,
and a correction named V-trace makes up for the outdated policies they play with. Its residual
network is still a common choice for learning from pixels.

## Purpose and applications

Agents that learn many tasks at once need billions of steps. In [A3C](a3c.md) every worker computes
gradients of its own on slow CPUs. IMPALA's actors only play, so one GPU can learn from large
batches at 250,000 screens per second.

It was built for one agent that solves the 30 tasks of DeepMind Lab, some of which are given in
words. Its way of dividing the work lives on in several libraries, and its network is the usual one
for the Procgen games.

## Key innovations

- **Actors and learners** (§3): actors send whole sequences of 100 steps instead of gradients and
  fetch new weights before each one. The learner never waits for them.
- **V-trace** (§4.1): while an actor plays, the learner's policy moves on. V-trace weights every
  step by how likely it is under the new policy, with weights cut off at 1, and yields targets for
  the value and advantages for the policy.
- **A deeper network** (Figure 3): 15 convolutions with residual blocks but few filters. It doubles
  the median score on Atari games, for IMPALA and for A3C.

## Architecture

Reference variant: the deep agent for DeepMind Lab, as released.

| Stage | Operation | Output shape |
|---|---|---|
| Screen | colors, divided by 255 | `[T, N, 3, 72, 96]` |
| Stage 1 | convolution, pooling to half the size, 2 residual blocks | `[TN, 16, 36, 48]` |
| Stages 2 and 3 | the same with 32 filters each | `[TN, 32, 9, 12]` |
| Hidden layer | ReLU, 256 units, ReLU | `[TN, 256]` |
| Task | numbers of the words, vectors of size 20, LSTM with 64 cells | `[TN, 64]` |
| Memory | LSTM with 256 cells; also reads the last reward and action | `[T, N, 256]` |
| Heads | policy for 9 actions, and value | `[T, N, 9]`, `[T, N]` |

A residual block has two convolutions of 3x3, each after a ReLU. The **shallow** network has two
convolutions as in A3C instead of the three stages.

For **Atari** the deep network reads the last four screens in gray, and there is no LSTM.

## Features

- **Input:** screens, the last reward and action, and a task in words.
- **Output:** a random action; the value is for training.
- **Memory:** the LSTM, whose state is cleared at the start of a game.
- **Checkpoints:** none by the authors; CleanRL has trained the network on Atari games with PPO.

## Compute and data

- **Data:** DMLab-30, a set of 30 tasks, and 57 Atari games with 200 million screens each; sequences
  of 100 steps for DeepMind Lab and 20 for Atari, batches of 32.
- **Speed:** 250,000 screens per second with 500 CPUs and one Nvidia P100; A3C on 200 CPUs reaches
  46,000 to 50,000.
- **DMLab-30**, mean score in percent of humans with at most 100% per task: deep 46.5%, with
  settings adapted during training 49.4%, shallow 37.1%, A3C deep 23.8%. A network per task reaches
  44.5%, so the tasks help each other.
- **Atari**, one network per game, median / mean: deep 191.8 / 957.6%, shallow 93.2 / 466.4%; A3C
  deep 117.9 / 503.6%. One network for all 57 games: 59.7 / 176.9%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| IMPALA shallow | 2018 | two convolutions; `deep=false` | — |
| IMPALA for Atari | 2018 | deep network without LSTM; `IMPALAAtari` | — |
| PopArt-IMPALA | 2018 | brings the returns of all tasks to a common size; median of 110.7% with one network for all Atari games | — |
| TorchBeast | 2019 | version in PyTorch; pads the pooling on both sides | — |
| SEED RL | 2019 | the learner also evaluates the network for the actors | — |
| Wider IMPALA networks | 2019 | 2 or 4 times as many filters, which generalize better in Procgen | — |

## Lineage

- **Predecessors:** [A3C](a3c.md), [DQN](dqn.md), Retrace, [ResNet](resnet.md), [LSTM](lstm.md).
- **Successors:** PopArt-IMPALA, SEED RL, TorchBeast, [AlphaStar](alphastar.md).

## Strengths and weaknesses

### Strengths

- Uses GPUs well and grows to hundreds of actors.
- Learns stably from data of slightly older policies.
- The network is small and better than those of DQN and A3C.

### Weaknesses

- The correction only covers small differences between the policies; older data needs a replay with
  more care.
- Needs hundreds of CPUs for the reported speed.
- With one network for all Atari games it stays behind humans on the median game.

## SiNND

```sinnd
import std.nn

# --- the agent ---

layer Residual(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Two convolutions, each after a ReLU, and a skip connection."""
    h = Conv(ReLU(x), out=C, kernel=3, pad=:same)
    y = x + Conv(ReLU(h), out=C, kernel=3, pad=:same)
}

layer Halve(x: [N, C, H, W]) -> (y: [N, C, (H + 1) ÷ 2, (W + 1) ÷ 2]) {
    """
    Largest value of 3x3 places in steps of two. The padding is that of TensorFlow: an even size is
    padded at the end only.
    """
    y = MaxPool(x, kernel=3, stride=2, pad=(H % 2, W % 2, 1, 1))
}

layer DeepNetwork(frames: [N, C, H, W]; channels: (int...) = (16, 32, 32), hidden: int = 256)
    -> (x: [N, hidden]) {
    """
    Three stages of a convolution, a pooling that halves the size, and two residual blocks: 15
    convolutions in all.
    """
    x = frames
    for c in channels {
        x = Halve(Conv(x, out=c, kernel=3, pad=:same))
        for _ in 0:2 {
            x = Residual(x)
        }
    }
    x = ReLU(Linear(Flatten(ReLU(x)), out=hidden))
}

layer ShallowNetwork(frames: [N, C, H, W]; hidden: int = 256) -> (x: [N, hidden]) {
    """The small network: two convolutions, as in A3C."""
    x = ReLU(Conv(frames, out=16, kernel=8, stride=4))
    x = ReLU(Conv(x, out=32, kernel=4, stride=2))
    x = ReLU(Linear(Flatten(x), out=hidden))
}

layer Instruction(@dtype(:int64) words: [N, L], @dtype(:int64) length: [N]; buckets: int = 1000,
                  dim: int = 20, hidden: int = 64) -> (y: [N, hidden]) {
    """
    Reads the task given in words. Every word is one of 1,000 numbers, computed from its letters. The
    result is the output at the last word, or zeros for a task without words.
    """
    (y, _, _) = LSTM(Embedding(words; num=buckets, dim); hidden)
    last = Unsqueeze(arange(L), axis=0) .== Unsqueeze(length - 1, axis=1)
    y = Sum(Where(Unsqueeze(last, axis=2), y, 0.0), axes=1)
}

layer Heads(x: [B..., D]; actions: int)
    -> (action: [B...], logits: [B..., actions], value: [B...]) {
    """Policy and value; the action is drawn from the policy by adding Gumbel noise."""
    logits = Linear(x, out=actions)
    value = Squeeze(Linear(x, out=1), axis=-1)
    noise = -log(-log(max(random_uniform_like(logits), 1e-30)))
    action = ArgMax(logits + noise; axis=-1)
}

model IMPALA(frames: [T, N, 3, 72, 96], reward: [T, N], done: [T, N],
             @dtype(:int64) last_action: [T, N], @dtype(:int64) words: [T, N, L],
             @dtype(:int64) length: [T, N], h: [N, D], c: [N, D]; D: int = 256, actions: int = 9,
             deep: bool = true)
    -> (action: [T, N], logits: [T, N, actions], value: [T, N], next_h: [N, D], next_c: [N, D]) {
    """
    The agent for DeepMind Lab, for `T` steps of `N` games: colors of the screen (0..255), the last
    reward and action, and the task in words. `done` is 1 where a new game starts, which clears the
    state of the LSTM. `deep=false` is the small network of the paper.
    """
    let cell = LSTMCell(; hidden=D)
    x = Rearrange(frames, [T, N, C, H, W], [(T, N), C, H, W]) / 255.0
    if deep {
        x = DeepNetwork(x; hidden=D)
    } else {
        x = ShallowNetwork(x; hidden=D)
    }
    task = Instruction(Rearrange(words, [T, N, L], [(T, N), L]), Rearrange(length, [T, N], [(T, N)]))
    before = Where(Unsqueeze(last_action, axis=2) .== arange(actions), 1.0, 0.0)
    clipped = Unsqueeze(min(max(reward, -1.0), 1.0), axis=2)
    x = Rearrange(x, [(T, N), D], [T, N, D])
    task = Rearrange(task, [(T, N), E], [T, N, E])
    x = Concat(x, clipped, before, task, axis=2)
    next_h = h
    next_c = c
    y = scan (now, new) in (x, done), axis=0 {
        keep = Unsqueeze(1.0 - new, axis=1)
        (next_h, next_c) = cell(now, next_h .* keep, next_c .* keep)
        yield next_h
    }
    (action, logits, value) = Heads(y; actions)
}

model IMPALAAtari(frames: [N, 4, 84, 84]; actions: int = 18, hidden: int = 256)
    -> (action: [N], logits: [N, actions], value: [N]) {
    """
    The agent for Atari games: the deep network on the last four screens in gray (0..1), without an
    LSTM. Later work calls it the IMPALA network.
    """
    (action, logits, value) = Heads(DeepNetwork(frames; hidden); actions)
}

# --- training targets ---

model VTrace(log_ratio: [T, N], discount: [T, N], reward: [T, N], value: [T, N], last_value: [N];
             max_ratio: float = 1.0) -> (target: [T, N], advantage: [T, N]) {
    """
    V-trace: targets for the value function and advantages for the policy from `T` steps that an
    older policy played. `log_ratio` is log π(a|x) - log μ(a|x) for the learner's policy π and the
    actor's policy μ, `last_value` the value of the state after the last step.
    """
    ratio = exp(log_ratio)
    clipped = min(ratio, max_ratio)
    last = Unsqueeze(last_value, axis=0)
    delta = clipped .* (reward + discount .* Concat(value[1:end], last, axis=0) - value)
    correction = zeros_like(last_value)
    corrections = scan (d, g, c) in (delta, discount, min(ratio, 1.0)), axis=0, reverse=true {
        correction = d + g .* c .* correction
        yield correction
    }
    target = value + corrections
    advantage = clipped .* (reward + discount .* Concat(target[1:end], last, axis=0) - value)
}
```

- **Fidelity:** faithful. `IMPALA` is the released agent with both networks, for sequences of
  several games; `IMPALAAtari` the deep network for Atari; `VTrace` computes the targets of
  training. Left out: the loss, and turning words into numbers, which the released code does by
  hashing them to 1,000 values.
- **Checked:** `IMPALA` and `VTrace` with random weights against a transcription of the official
  code, with new games within the sequence and tasks without words: within 1.1e-6. `IMPALAAtari`
  with the released weights of CleanRL for Pong within 2.6e-6.
- **Played:** `IMPALAAtari` with these weights won 4 games of Pong with 21, 21, 21 and 20 points.
- **Pooling:** the padding is that of TensorFlow, at the end only for even sizes. With padding on
  both sides, as in TorchBeast, the weights of CleanRL give other results.
- **LSTM:** the official cells add 1 to the bias of the forget gate; with their weights this has to
  be added to `bias_ih`. The cells here have a second bias.
- **Shallow network for Atari:** according to the paper it has three convolutions; see `nature=true`
  in [A3C](a3c.md).
- **Parameters:** 1,629,290 for `IMPALA`, 1,231,706 with `deep=false` (the paper says 1.6 and 1.2
  million), 1,094,115 for `IMPALAAtari`.
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `Linear`, `Flatten`, `LSTM`, `Embedding`, `Unsqueeze`,
  `arange`, `Sum`, `Where`, `Squeeze`, `log`, `max`, `random_uniform_like`, `ArgMax`, `LSTMCell`,
  `Rearrange`, `min`, `Concat`, `exp`, `zeros_like`.
- **Local layers:** `Residual`, `Halve`, `DeepNetwork`, `ShallowNetwork`, `Instruction`, `Heads`.
- **ONNX:** exports with `sinnd-onnx`, 125 nodes for `IMPALA`, 56 for `IMPALAAtari` and 24 for
  `VTrace`.

## References

- **Paper:** Lasse Espeholt, Hubert Soyer, Remi Munos, Karen Simonyan, Volodymir Mnih, Tom Ward,
  Yotam Doron, Vlad Firoiu, Tim Harley, Iain Dunning, Shane Legg, Koray Kavukcuoglu, "IMPALA:
  Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures", ICML 2018.
  <https://arxiv.org/abs/1802.01561>
- **Code:** <https://github.com/google-deepmind/scalable_agent>
- **Reference implementation:** TorchBeast, <https://github.com/facebookresearch/torchbeast>;
  CleanRL, <https://github.com/vwxyzjn/cleanrl>
- **Further reading:** Matteo Hessel et al., "Multi-task Deep Reinforcement Learning with PopArt",
  AAAI 2019, <https://arxiv.org/abs/1809.04474>; Heinrich Küttler et al., "TorchBeast: A PyTorch
  Platform for Distributed RL", 2019, <https://arxiv.org/abs/1910.03552>; Lasse Espeholt et al.,
  "SEED RL: Scalable and Efficient Deep-RL with Accelerated Central Inference", ICLR 2020,
  <https://arxiv.org/abs/1910.06591>; Karl Cobbe et al., "Leveraging Procedural Generation to
  Benchmark Reinforcement Learning", 2019, <https://arxiv.org/abs/1912.01588>
