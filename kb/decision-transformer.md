---
name: Decision Transformer
aliases: [DT]
authors: [Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, et al.]
organization: [UC Berkeley, Facebook AI Research, Google Brain]
published: 2021-06-02
venue: NeurIPS 2021
field: reinforcement-learning
tags: [reinforcement-learning, offline-rl, transformer, gpt, sequence-modeling, return-conditioning, continuous-control, atari]
parameters:
  HalfCheetah: 0.73M
  Atari: 1.7M
  Multi-Game DT-200M: 200M
license: MIT
sinnd: faithful
---

# Decision Transformer

Decision Transformer treats reinforcement learning as the continuation of a sequence. A small GPT
reads the reward that is still wanted, the states and the actions so far, and predicts the next
action. It needs no value function and no policy gradient, only recorded games.

## Purpose and applications

Offline reinforcement learning has to find a good policy in a fixed set of recorded episodes,
without trying anything out. Most methods learn a value function for this. Such a function gives
wrong, often too high values for actions that are not in the data, so these methods need extra terms
that keep the policy close to the data.

Decision Transformer avoids values altogether. In training it sees, for each step, the sum of
rewards that followed. In use one asks for a high sum and gets the actions that belong to it. It is
used as a simple baseline for learning from recorded data, and its view of behavior as a token
sequence was taken up by generalist agents such as [Gato](gato.md).

## Key innovations

- **Episodes as sequences**: every step becomes three tokens, the return-to-go (the sum of the
  rewards from here to the end), the state and the action. A causal transformer models the whole
  sequence.
- **Asking for a result**: at the start the user sets the return that the agent should reach. After
  every step the reward received is subtracted from it.
- **Plain supervised training**: the token of a state predicts the action that was taken, with a
  squared error or a cross-entropy. Nothing is bootstrapped, so rewards that come late are no
  special problem.
- **One time for three tokens**: a learned vector per time step is added to all three tokens of the
  step, instead of a position per token.

## Architecture

Reference variant: the model for HalfCheetah, a simulated robot with 17 values as state and 6 joints
to move.

| Stage | Operation | Output shape |
|---|---|---|
| Input | the last 20 steps: returns, states, actions, time | `[N, T]`, `[N, T, 17]`, `[N, T, 6]`, `[N, T]` |
| Tokens | one linear layer per kind, plus the vector of the time step | 3 times `[N, T, 128]` |
| Sequence | return, state, action of step 1, then of step 2, ...; layer norm | `[N, 3T, 128]` |
| Transformer | 3 blocks of GPT-2 with 1 head, ReLU and 512 hidden units, layer norm | `[N, 3T, 128]` |
| Next action | from the tokens of the states: linear, tanh | `[N, T, 6]` |

The action of the present step is not known yet, so it is 0; the token of the state does not see it.
The model can also predict the next state and return from the tokens of the actions. The authors
found no gain from that and do not train it.

**Atari:** the state is the last four screens, 84x84 pixels in gray. They pass the three
convolutions of [DQN](dqn.md) and a linear layer. All three kinds of tokens go through a tanh
instead of a layer norm, and there is one time for the whole context plus a learned position for
every token. The transformer has 6 blocks with 8 heads and GELU, and predicts one score per button.

## Features

- **Input:** a target return and the recent history; 20 steps for the robots, 5 for Reacher, 30 for
  Atari and 50 for Pong.
- **Output:** continuous actions between -1 and 1, or scores for discrete actions.
- **Control by the target:** on most tasks the return reached follows the return asked for, up to
  the best in the data; on Seaquest somewhat beyond it.
- **Step by step:** the whole context is computed again for each action; the official code keeps no
  cache.
- **Checkpoints:** none by the authors. Others have published models for the robots, which the
  Transformers library loads.

## Compute and data

- **Training data:** D4RL for the robots, with 25,000 to 2 million steps per task; 1% of the DQN
  replay data for Atari, 500,000 steps per game.
- **Training:** 100,000 steps with batches of 64 for the robots, 5 epochs for Atari.
- **Robots**, mean of 9 settings, 100 is an expert: 74.7, CQL 63.9, plain imitation 46.4.
- **Atari**, 100 is a professional player: Breakout 267.5, Pong 106.1, Qbert 15.4, Seaquest 2.5. CQL
  reaches 211.1, 111.9, 104.2 and 1.7.
- **Key-to-Door**, where a key picked up early only pays off at the end: 94.6% solved after training
  on 10,000 random walks, CQL 13.3%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Percentile behavior cloning | 2021 | imitates only the best episodes, without a target; as good on the robots, much weaker on Atari | — |
| Trajectory Transformer | 2021 | every value is a token of its own; plans with beam search | — |
| Online Decision Transformer | 2022 | goes on learning by playing; random actions with a set entropy | — |
| Multi-Game Decision Transformer | 2022 | one model for 41 Atari games at 126% of human level; an image is 36 tokens, and the model predicts the return itself | — |
| Gato | 2022 | one model for games, robots, text and images; shows examples instead of a target return | [Gato](gato.md) |

## Lineage

- **Predecessors:** [GPT](gpt.md), [DQN](dqn.md) (screens and replay data), upside-down
  reinforcement learning and reward-conditioned policies (2019).
- **Successors:** Online and Multi-Game Decision Transformer, [Gato](gato.md).

## Strengths and weaknesses

### Strengths

- Trains like a language model, stable and with few settings.
- Copes with rewards that come late or only at the end.
- One model holds behavior of different quality, chosen by the target.
- Small and fast.

### Weaknesses

- The target return must be chosen by hand and in the right range.
- It learns only from the data it has and does not try anything new.
- A single target describes a task poorly when much depends on chance; the authors suggest to
  predict a distribution of returns.
- On several tasks, imitation of the best 10% of the episodes is just as good.

## SiNND

```sinnd
import std.nn

# --- parts ---

layer PastMask(@dtype(:float32) known: [N, T]; each: int, length: int)
    -> (mask: [N, 1, length, length]) {
    """
    Additive mask for steps that are only padding, each with `each` tokens. A token always sees
    itself, so that no row is empty.
    """
    token = Rearrange(Expand(Unsqueeze(known, axis=2), [N, T, each]), [N, T, K], [N, (T, K)])
    itself = Unsqueeze(arange(length), axis=1) .== arange(length)
    seen = Or(Unsqueeze(token, axis=1) .> 0.5, itself)
    mask = Unsqueeze(Where(seen, 0.0, -1e9), axis=1)
}

layer Block(x: [N, L, D], mask = nothing; heads: int, act: layer) -> (y: [N, L, D]) {
    """A block of GPT-2: every token sees itself and what came before."""
    x = x + MultiHeadAttention(LayerNorm(x), mask=mask; heads, causal=true)
    y = x + MLP(LayerNorm(x); act)
}

# --- models ---

model DecisionTransformer(returns: [N, T], states: [N, T, S], actions: [N, T, A],
                          @dtype(:int64) timesteps: [N, T], known: [N, T]; S: int = 17, A: int = 6,
                          dim: int = 128, layers: int = 3, heads: int = 1, longest: int = 1000)
    -> (next_actions: [N, T, A], next_states: [N, T, S], next_returns: [N, T]) {
    """
    The model for continuous control. `returns` holds the reward still wanted at every step, divided
    by a scale of the task, `states` are normalized with the mean and deviation of the data. The
    action of the present step is not known yet: it is 0, and `next_actions[:, -1]` is the answer.
    `known` is 0 for padding in front of a short history.
    """
    time = Embedding(timesteps; num=longest, dim)
    r = Linear(Unsqueeze(returns, axis=2), out=dim) + time
    s = Linear(states, out=dim) + time
    a = Linear(actions, out=dim) + time
    x = LayerNorm(Rearrange(Stack(r, s, a; axis=2), [N, T, K, D], [N, (T, K), D]))
    mask = PastMask(known; each=3, length=3T)
    for _ in 0:layers {
        x = Block(x, mask; heads, act=ReLU)
    }
    x = Reshape(LayerNorm(x), [N, T, 3, dim])
    next_actions = Tanh(Linear(x[:, :, 1], out=A))
    next_states = Linear(x[:, :, 2], out=S)
    next_returns = Squeeze(Linear(x[:, :, 2], out=1), axis=2)
}

model DecisionTransformerAtari(returns: [N, T], frames: [N, T, 4, 84, 84],
                               @dtype(:int64) past_actions: [N, T - 1],
                               @dtype(:int64) timestep: [N]; context: int = 30, actions: int = 18,
                               dim: int = 128, layers: int = 6, heads: int = 8,
                               longest: int = 10000)
    -> (logits: [N, T, actions]) {
    """
    The model for games: a small convolutional network reads the last four screens of every step.
    `past_actions` are those of all steps but the last. Tokens are numbered inside the context, and
    `timestep` tells how long the game already lasts.
    """
    param place: [3context + 1, dim]
    r = Tanh(Linear(Unsqueeze(returns, axis=2), out=dim))
    f = Rearrange(frames, [N, T, C, H, W], [(N, T), C, H, W])
    f = ReLU(Conv(f, out=32, kernel=8, stride=4))
    f = ReLU(Conv(f, out=64, kernel=4, stride=2))
    f = Flatten(ReLU(Conv(f, out=64, kernel=3)))
    s = Rearrange(Tanh(Linear(f, out=dim)), [(N, T), D], [N, T, D])
    a = Tanh(Embedding(past_actions; num=actions, dim))
    # the last step has no action yet
    a = Concat(a, zeros([N, 1, dim]), axis=1)
    x = Rearrange(Stack(r, s, a; axis=2), [N, T, K, D], [N, (T, K), D])
    time = Unsqueeze(Embedding(timestep; num=longest + 1, dim), axis=1)
    x = x .+ time .+ place[0:3T]
    for _ in 0:layers {
        x = Block(x; heads, act=GELU)
    }
    x = Reshape(LayerNorm(x), [N, T, 3, dim])
    logits = Linear(x[:, :, 1], out=actions, use_bias=false)
}
```

- **Fidelity:** faithful to the official code: `DecisionTransformer` is the model for the robots,
  `DecisionTransformerAtari` the one for games. Left out: dropout, training, and the loop that plays
  and lowers the target. A token embedding that both official models hold but never use is not in
  the block.
- **Paper and code:** the paper puts a layer norm behind each of the three linear layers; the code
  has a single one for all tokens, as here. The target for Qbert is 2,500 in the paper and 14,000 in
  the code, that for Seaquest 1,450 and 1,150.
- **Checked:** against the Transformers library with two published models, for Hopper (`S=11, A=3`)
  and HalfCheetah: actions, states and returns agree within 9e-7, also for short histories with
  padding. The model for Atari was compared with a transcription of the official code with random
  weights, within 9e-7 for 1, 5 and 30 steps.
- **Played:** through the export, the model trained on expert data makes HalfCheetah reach returns
  of 10,752, 10,423 and 10,775 in three episodes of 1,000 steps (target 12,000). The model trained
  on medium data makes Hopper reach 1,687 on average over 20 episodes (target 3,600). The simulator
  is version 4 of the Gymnasium tasks.
- **Input:** `returns` is divided by 1,000 for these robots, `states` are normalized with mean and
  deviation of the training data. Atari takes returns as they are and pixels in 0..1.
- **Parameters:** 729,880 for HalfCheetah and 727,567 for Hopper. The Atari model has 1,685,920 with
  18 actions plus 128 for each time step up to `longest`; the official code sizes this table by the
  longest episode in the data. Here 10,001 rows make it 2,966,048.
- **Std ops:** `Rearrange`, `Expand`, `Unsqueeze`, `arange`, `Or`, `Where`, `MultiHeadAttention`,
  `LayerNorm`, `MLP`, `Embedding`, `Linear`, `Stack`, `ReLU`, `Reshape`, `Tanh`, `Squeeze`, `Conv`,
  `Flatten`, `Concat`, `zeros`, `GELU`.
- **Local layers:** `PastMask`, `Block`.
- **ONNX:** exports with `sinnd-onnx`, 120 nodes for `DecisionTransformer` and 161 for
  `DecisionTransformerAtari`.

## References

- **Paper:** Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Michael Laskin,
  Pieter Abbeel, Aravind Srinivas, Igor Mordatch, "Decision Transformer: Reinforcement Learning via
  Sequence Modeling", NeurIPS 2021. <https://arxiv.org/abs/2106.01345>
- **Code:** <https://github.com/kzl/decision-transformer>
- **Reference implementation:**
  <https://huggingface.co/docs/transformers/model_doc/decision_transformer>, models
  <https://huggingface.co/edbeeching/decision-transformer-gym-hopper-medium> and
  <https://huggingface.co/edbeeching/decision-transformer-gym-halfcheetah-expert>
- **Further reading:** Michael Janner, Qiyang Li, Sergey Levine, "Offline Reinforcement Learning as
  One Big Sequence Modeling Problem", NeurIPS 2021, <https://arxiv.org/abs/2106.02039>; Qinqing
  Zheng, Amy Zhang, Aditya Grover, "Online Decision Transformer", ICML 2022,
  <https://arxiv.org/abs/2202.05607>; Kuang-Huei Lee et al., "Multi-Game Decision Transformers",
  NeurIPS 2022, <https://arxiv.org/abs/2205.15241>
