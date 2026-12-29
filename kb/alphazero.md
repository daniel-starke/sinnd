---
name: AlphaGo and AlphaZero
aliases: [AlphaGo, AlphaGo Zero, AlphaZero]
authors: [David Silver, Aja Huang, Chris J. Maddison, Arthur Guez, Laurent Sifre, et al.]
organization: [Google DeepMind, Google]
published: 2016-01-27
venue: Nature 2016
field: reinforcement-learning
tags: [reinforcement-learning, board-games, go, chess, tree-search, self-play, cnn, resnet]
parameters:
  AlphaGo policy: 3.88M
  AlphaGo value: 3.98M
  AlphaGo Zero (20 blocks): 22.8M
  AlphaGo Zero (40 blocks): 46.4M
  AlphaZero (chess): 23.5M
compute:
  AlphaGo Zero (20 blocks): 8.1 GMACs @ 17x19²
  AlphaZero (chess): 1.5 GMACs @ 119x8²
license: none (no official code); BSD-3-Clause (ELF OpenGo)
sinnd: faithful
---

# AlphaGo and AlphaZero

AlphaGo was the first program to beat a professional Go player. A tree search looks ahead, guided by
networks that suggest moves and judge positions. AlphaZero reduces this to a single residual network
that learns Go, chess and shogi from the rules alone, by playing against itself.

## Purpose and applications

Go has too many moves for a full search, and no simple formula tells who is ahead. AlphaGo answers
both with networks: a policy network limits the search to good moves, a value network judges a
position without playing it to the end.

The method applies to problems with known rules where moves can be tried out in advance. DeepMind
released neither code nor networks; Leela Zero, ELF OpenGo and KataGo are open versions for Go.

## Key innovations

- **Policy and value networks in a tree search** (AlphaGo): a move is tried more often the higher
  its value so far and the more likely the policy finds it.
- **The search as a teacher** (AlphaGo Zero): the search plays better than the network alone, so the
  network is trained to predict the moves of the search and the winner of the game.
- **One network with two heads** (AlphaGo Zero): a residual network replaces two separate ones,
  playouts to the end of the game and hand-made features.
- **One method for three games** (AlphaZero): no use of the symmetries of the Go board, and draws
  are possible.

## Architecture

Reference variant: AlphaZero for chess.

| Stage | Operation | Output shape |
|---|---|---|
| Board | 8 positions with 14 planes each: 6 kinds of pieces per player and 2 for repetitions; 7 planes for color, castling and counters | `[N, 119, 8, 8]` |
| First block | convolution of 3x3, batch norm, ReLU | `[N, 256, 8, 8]` |
| Body | 19 residual blocks with two convolutions of 3x3 each | `[N, 256, 8, 8]` |
| Policy | convolution block, convolution to 73 planes, softmax over all legal moves | `[N, 73, 8, 8]` |
| Value | convolution of 1x1 to one plane, 256 units, tanh | `[N]` |

A move in chess is a square to start from and one of 73 ways to go on: 56 for the queen's directions
and distances, 8 for the knight and 9 for promotions to other pieces. In Go the policy head has 2
planes and a dense layer to 361 points and the pass.

**AlphaGo** (2016) has two networks without residual connections: 12 convolutions with 192 filters
on 48 planes of features such as liberties and ladders, then one filter with a bias per point for
the policy, or a hidden layer of 256 units for the value.

The search repeats the same steps: it walks down the tree along the moves with the best `Q + U`,
where `U` grows with the probability of the policy and shrinks with the number of visits; it
evaluates a new position with the network; and it adds the value to all moves on the way. The move
visited most often is played.

## Features

- **Input:** planes of the last 8 positions; the rules supply the legal moves.
- **Output:** a probability for each move, and the expected outcome from -1 (loss) to 1 (win).
- **Strength on demand:** more search makes the same network stronger. AlphaGo Zero has an Elo
  rating of 5,185 with search and 3,055 without.
- **Checkpoints:** none by DeepMind; ELF OpenGo, Leela Zero and KataGo have released theirs.

## Compute and data

- **AlphaGo:** the policy learned from 30 million positions of human games and predicts 57.0% of the
  moves; then came games against older versions of itself. It won 99.8% of 495 games against other
  programs and beat Fan Hui 5:0, and a later version Lee Sedol 4:1. The distributed version used
  1,202 CPUs and 176 GPUs.
- **AlphaGo Zero:** 4.9 million games against itself in 3 days for 20 blocks, which then beat the
  version of the match with Lee Sedol 100:0; 29 million games in 40 days for 40 blocks. It plays on
  one machine with 4 TPUs, with 1,600 simulations per move in training.
- **AlphaZero:** 700,000 steps with 4,096 positions each, 5,000 TPUs for the games and 16 for
  training; 9 hours for chess, 12 hours for shogi, 13 days for Go; 800 simulations per move.
- **Results of AlphaZero:** 155 wins and 6 losses in 1,000 games against Stockfish, 91.2% wins
  against Elmo in shogi, 61% against AlphaGo Zero. It looks at 60,000 positions per second,
  Stockfish at 60 million.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| AlphaGo Lee | 2016 | 256 filters, value learned from games of AlphaGo against itself; 48 TPUs | — |
| AlphaGo Master | 2017 | network and training of AlphaGo Zero, but with the features and playouts of AlphaGo and a start from human games; 60:0 against professionals | — |
| AlphaGo Zero | 2017 | one residual network, no human games; `AlphaGoZero`, `blocks=39` for the large one | — |
| AlphaZero | 2017 | chess, shogi and Go; `AlphaZero`, for shogi with `planes=362, size=9, moves=139` | — |
| Leela Zero | 2017 | open AlphaGo Zero, games computed by volunteers | — |
| ELF OpenGo | 2019 | open AlphaZero for Go, 2,000 GPUs for 9 days; 20:0 against professionals | — |
| KataGo | 2019 | predicts score and territory as well; about 50 times less computation than ELF OpenGo | — |
| MuZero | 2019 | learns the rules too and searches in its own model | [MuZero](muzero.md) |

## Lineage

- **Predecessors:** Monte Carlo tree search, TD-Gammon, networks that predict moves in Go,
  [DQN](dqn.md), [ResNet](resnet.md).
- **Successors:** [MuZero](muzero.md), Leela Zero, ELF OpenGo, KataGo.

## Strengths and weaknesses

### Strengths

- Stronger than all humans and earlier programs in Go, chess and shogi.
- AlphaZero needs only the rules, no human games or features.
- The search corrects errors of the network, and its strength can be chosen by the time it gets.

### Weaknesses

- Needs exact rules of a game without hidden information; [MuZero](muzero.md) removes the first
  condition.
- Training is very expensive: AlphaZero used thousands of TPUs.
- Hundreds of evaluations of the network per move.

## SiNND

```sinnd
import std.nn

# --- AlphaGo (2016) ---

layer GoTrunk(planes: [N, C, H, W]; filters: int) -> (x: [N, filters, H, W]) {
    """Twelve convolutions that keep the size of the board."""
    x = ReLU(Conv(planes, out=filters, kernel=5, pad=:same))
    for _ in 1:12 {
        x = ReLU(Conv(x, out=filters, kernel=3, pad=:same))
    }
}

model AlphaGoPolicy(planes: [N, C, size, size]; C: int = 48, size: int = 19, filters: int = 192)
    -> (policy: [N, points]) {
    """
    Policy network of AlphaGo: the probability of a stone on every point. The last layer has one
    filter with a bias of its own for each point.
    """
    let points = size * size
    param bias: [points]
    x = Conv(GoTrunk(planes; filters), out=1, kernel=1, use_bias=false)
    policy = Softmax(Flatten(x) .+ bias)
}

model AlphaGoValue(planes: [N, C, size, size]; C: int = 49, size: int = 19, filters: int = 192,
                   hidden: int = 256) -> (value: [N]) {
    """
    Value network of AlphaGo: the outcome for the player to move, -1 for a loss and 1 for a win.
    The additional plane is the color of that player.
    """
    x = ReLU(Conv(GoTrunk(planes; filters), out=1, kernel=1))
    x = ReLU(Linear(Flatten(x), out=hidden))
    value = Squeeze(Tanh(Linear(x, out=1)), axis=1)
}

# --- AlphaGo Zero and AlphaZero ---

layer ConvBlock(x: [N, C, H, W]; filters: int, kernel: int = 3) -> (y: [N, filters, H, W]) {
    """Convolution, batch normalization and ReLU."""
    y = ReLU(BatchNorm(Conv(x; out=filters, kernel, pad=:same, use_bias=false)))
}

layer ResidualBlock(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Two convolutions with a skip connection before the last ReLU."""
    h = BatchNorm(Conv(ConvBlock(x; filters=C), out=C, kernel=3, pad=:same, use_bias=false))
    y = ReLU(h + x)
}

layer Body(board: [N, P, H, W]; blocks: int, filters: int) -> (x: [N, filters, H, W]) {
    """One convolutional block and `blocks` residual blocks."""
    x = ConvBlock(board; filters)
    for _ in 0:blocks {
        x = ResidualBlock(x)
    }
}

layer ValueHead(x: [N, C, H, W]; hidden: int = 256) -> (value: [N]) {
    """Expected outcome for the player to move, in -1..1."""
    h = ReLU(Linear(Flatten(ConvBlock(x; filters=1, kernel=1)), out=hidden))
    value = Squeeze(Tanh(Linear(h, out=1)), axis=1)
}

model AlphaGoZero(board: [N, planes, size, size]; planes: int = 17, size: int = 19, blocks: int = 19,
                  filters: int = 256) -> (policy: [N, moves], value: [N]) {
    """
    One network for policy and value, for Go. `board` has the stones of both players in the last 8
    positions and the color to play. The last of the `moves` is to pass. `blocks=39` is the large
    network.
    """
    let moves = size * size + 1
    x = Body(board; blocks, filters)
    policy = Softmax(Linear(Flatten(ConvBlock(x; filters=2, kernel=1)), out=moves))
    value = ValueHead(x)
}

model AlphaZero(board: [N, planes, size, size], legal: [N, moves, size, size]; planes: int = 119,
                size: int = 8, moves: int = 73, blocks: int = 19, filters: int = 256)
    -> (policy: [N, moves, size, size], value: [N]) {
    """
    The same body for chess, with a policy in planes: which of the 73 ways to move is taken from
    which square. `legal` is 1 for the moves the rules allow; the others get probability 0. Shogi has
    `planes=362, size=9, moves=139`.
    """
    x = Body(board; blocks, filters)
    logits = Conv(ConvBlock(x; filters), out=moves, kernel=3, pad=:same)
    logits = Flatten(Where(legal .> 0, logits, -inf))
    policy = Reshape(Softmax(logits), [N, moves, size, size])
    value = ValueHead(x)
}
```

- **Fidelity:** faithful for the networks. The tree search is left out, since it needs the rules of
  the game; the same search on a learned model is part of [MuZero](muzero.md). Also left out:
  training, the playout policy of AlphaGo, and the random rotation of the board that AlphaGo Zero
  uses in its search.
- **Choices:** the paper does not give the size of the filters in the policy head of AlphaZero for
  chess; the block uses 3x3 and 256 filters, the values it gives for all convolutions.
- **Checked:** `AlphaGoZero` with the released weights of ELF OpenGo (20 residual blocks, 18 planes)
  against a transcription of its code on 30 positions of a game it played against itself: policy
  within 1.8e-4, value within 5.3e-5, the same best move everywhere. The biases of its convolutions,
  which the block does not have, were moved into the batch norm. The other models, also for shogi,
  with random weights and fewer filters against PyTorch: within 1.1e-6.
- **Parameters:** 3,882,793 and 3,980,162 for the policy and value network of AlphaGo, 22,827,877
  for `AlphaGoZero` (46,441,317 with 39 residual blocks), 23,483,212 for `AlphaZero` (24,199,566 for
  shogi).
- **Std ops:** `ReLU`, `Conv`, `Softmax`, `Flatten`, `Linear`, `Squeeze`, `Tanh`, `BatchNorm`,
  `Where`, `Reshape`.
- **Local layers:** `GoTrunk`, `ConvBlock`, `ResidualBlock`, `Body`, `ValueHead`.
- **ONNX:** exports with `sinnd-onnx`, 28 nodes for `AlphaGoPolicy`, 35 for `AlphaGoValue`, 155 for
  `AlphaGoZero` and 164 for `AlphaZero`.

## References

- **Paper:** David Silver, Aja Huang, Chris J. Maddison, Arthur Guez, Laurent Sifre et al.,
  "Mastering the game of Go with deep neural networks and tree search", Nature 529, 2016.
  <https://doi.org/10.1038/nature16961>
- **Paper:** David Silver, Julian Schrittwieser, Karen Simonyan, Ioannis Antonoglou, Aja Huang et
  al., "Mastering the game of Go without human knowledge", Nature 550, 2017.
  <https://doi.org/10.1038/nature24270>
- **Paper:** David Silver, Thomas Hubert, Julian Schrittwieser, Ioannis Antonoglou, Matthew Lai et
  al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through
  self-play", Science 362, 2018. <https://doi.org/10.1126/science.aar6404>; first version "Mastering
  Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm", 2017,
  <https://arxiv.org/abs/1712.01815>
- **Code:** no official release.
- **Reference implementation:** ELF OpenGo, <https://github.com/pytorch/ELF>; Leela Zero,
  <https://github.com/leela-zero/leela-zero>
- **Further reading:** Yuandong Tian et al., "ELF OpenGo: An Analysis and Open Reimplementation of
  AlphaZero", ICML 2019, <https://arxiv.org/abs/1902.04522>; David J. Wu, "Accelerating Self-Play
  Learning in Go", 2019, <https://arxiv.org/abs/1902.10565>
