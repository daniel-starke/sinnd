---
name: MuZero
authors: [Julian Schrittwieser, Ioannis Antonoglou, Thomas Hubert, Karen Simonyan, Laurent Sifre, et al.]
organization: [DeepMind, University College London]
published: 2019-11-19
venue: Nature 2020
field: reinforcement-learning
tags: [reinforcement-learning, model-based, tree-search, board-games, atari, resnet, planning, latent]
parameters:
  MuZero (Atari, this block): 46.9M
  MuZero (Go, this block): 38.8M
  MuZero (Pong, LightZero): 603K
license: none (no official code); Apache-2.0 (LightZero)
sinnd: simplified
---

# MuZero

MuZero plans like [AlphaZero](alphazero.md) but is not told the rules. It learns a model that
predicts only what planning needs: the reward, the value and the policy after each action. The same
method plays Go, chess, shogi and 57 Atari games.

## Purpose and applications

A tree search needs to know what an action leads to. For board games the rules say so; for a video
game or a robot nobody has written them down. Earlier agents learned to predict the next picture,
which is hard and mostly useless for the decision.

MuZero brought search to Atari games. It has also been used to control the bitrate of video
compression.

## Key innovations

- **A model for planning only** (§3): the hidden state does not have to resemble the screen. It is
  trained only through the rewards, values and policies that the model predicts five steps ahead.
- **Three functions**: representation turns the past screens into a state, dynamics turns a state
  and an action into the next state and a reward, prediction gives policy and value.
- **Search for any rewards** (Appendix B): rewards may come at any time and have any size, so the
  values are scaled to 0..1 with the lowest and highest one seen in the tree.
- **Reanalyze** (Appendix H): old steps are searched again with the current network, which yields
  new targets without new play.

## Architecture

Reference variant: MuZero for Atari.

| Stage | Operation | Output shape |
|---|---|---|
| Input | last 32 screens in color and the 32 actions before them as planes | `[N, 128, 96, 96]` |
| Representation | two convolutions with stride 2 and two poolings, with 2, 3, 3 and 16 residual blocks in between and after | `[N, 256, 6, 6]` |
| State | scaled to 0..1 | `[N, 256, 6, 6]` |
| Dynamics | state and a plane per action, convolution, 16 residual blocks | `[N, 256, 6, 6]` |
| Reward, value | softmax over the whole numbers from -300 to 300, mean, scaled back | `[N]` |
| Policy | softmax | `[N, 18]` |
| Search | 50 simulations with dynamics and prediction | `[N, 18]` visits |

Each simulation starts at the present state and follows the actions with the best score, which adds
a bonus for likely and rarely tried actions to the value. At the first action not tried yet,
dynamics and prediction are evaluated once, and the value goes back up the path with all rewards on
the way. The action tried most often is played.

For **board games** the state has the size of the board, the action is a stone on an empty plane,
there are no rewards on the way, and the value changes its sign with every move. The rules are only
used to exclude illegal moves at the root.

## Features

- **Input:** screens, or planes of a board; the representation decides.
- **Output:** how often each action was tried, which is the improved policy, and a value.
- **Effort on demand:** the number of simulations can be changed after training: 800 per move for
  board games, 50 for Atari.
- **Checkpoints:** none by DeepMind; LightZero has trained small networks for several games.

## Compute and data

- **Training:** 1 million steps with 2,048 positions each for board games and 1,024 for Atari. Board
  games used 16 TPUs for training and 1,000 for play, Atari 8 and 32.
- **Atari**, 57 games, median / mean in percent of a human tester: 2,041.1 / 4,999.2% after 20
  billion screens in 12 hours; R2D2 has 1,920.6 / 4,024.9% after 37.5 billion.
- **Atari with 200 million screens:** MuZero Reanalyze has 731.1 / 2,168.9%, IMPALA 191.8 / 957.6%,
  Rainbow a median of 231.1%.
- **Board games:** as strong as AlphaZero in chess and shogi and slightly stronger in Go, with 16
  instead of 20 blocks per evaluation.
- **Search:** in Go, more time for the search helps as much as with the real rules. In Atari the
  gain ends at around 100 simulations.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MuZero Reanalyze | 2019 | searches old steps again; for little data | — |
| Sampled MuZero | 2021 | searches among a sample of the actions, for large or continuous sets | — |
| MuZero Unplugged | 2021 | learns from recorded data only | — |
| EfficientZero | 2021 | the predicted state must match that of the real next screen; 194.3% mean after 2 hours of play | — |
| Gumbel MuZero | 2022 | draws the actions at the root without replacement; learns with few simulations | — |
| LightZero | 2023 | library with small networks for one GPU; `MuZeroSmall` | — |
| Dreamer | 2019 | learns a policy in the model instead of searching | [Dreamer](dreamer.md) |

## Lineage

- **Predecessors:** [AlphaZero](alphazero.md), value prediction networks, [ResNet](resnet.md),
  [World Models](world-models.md), R2D2.
- **Successors:** EfficientZero, Sampled MuZero, Gumbel MuZero, LightZero.

## Strengths and weaknesses

### Strengths

- Plans without rules, for games with and without rewards on the way.
- The model ignores what does not matter for the decision.
- The search improves both the play and the targets of training.

### Weaknesses

- Many evaluations of the network per action.
- The published results need a lot of computation and billions of screens.
- The dynamics function has no randomness, so chance must be averaged.
- Nobody can see what the model believes, since it does not draw pictures.

## SiNND

```sinnd
import std.nn

# --- shared parts ---

layer ConvBlock(x: [N, C, H, W]; filters: int, kernel: int = 3, stride: int = 1)
    -> (y: [N, filters, H ÷ stride, W ÷ stride]) {
    """Convolution, batch normalization and ReLU; `stride=2` halves the size."""
    y = ReLU(BatchNorm(Conv(x; out=filters, kernel, stride, pad=kernel ÷ 2, use_bias=false)))
}

layer ResidualBlock(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """The block of AlphaZero: two convolutions and a skip connection."""
    h = BatchNorm(Conv(ConvBlock(x; filters=C), out=C, kernel=3, pad=:same, use_bias=false))
    y = ReLU(h + x)
}

layer Blocks(x: [N, C, H, W]; count: int) -> (y: [N, C, H, W]) {
    """`count` residual blocks."""
    y = x
    for _ in 0:count {
        y = ResidualBlock(y)
    }
}

layer Rescale(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Brings every hidden state to the range 0..1, that of the planes for the action."""
    low = Min(x, axes=(1, 2, 3), keepdims=true)
    high = Max(x, axes=(1, 2, 3), keepdims=true)
    y = (x .- low) ./ max(high - low, 1e-5)
}

layer Scalar(logits: [N, bins]) -> (x: [N]) {
    """
    Value or reward from a softmax over the whole numbers -300..300: their mean, then the inverse of
    h(x) = sign(x) (sqrt(|x| + 1) - 1) + 0.001 x, which training applies to the targets.
    """
    mean = Softmax(logits) * (arange(bins, step=1.0) - (bins - 1) / 2)
    root = (sqrt(1.0 + 0.004 * (abs(mean) + 1.001)) - 1.0) / 0.002
    x = sign(mean) .* (root .* root - 1.0)
}

layer At(table: [M, A], row: [N], column: [N]) -> (x: [N]) {
    """One entry of the table per pair of row and column."""
    x = GatherElements(Gather(table, row), Unsqueeze(column, axis=1); axis=1)[:, 0]
}

# --- the search ---

layer Choose(@dtype(:int64) node: [N], @dtype(:int64) root: [N], counts: [M, A], totals: [M, A],
             rewards: [M, A], priors: [M, A], low: [N], high: [N]; discount: float, c1: float, c2: float)
    -> (action: [N]) {
    """
    The action with the best score at a node (Eq. 2): its value, scaled to 0..1 with the lowest and
    the highest one in the tree, plus a bonus for likely actions that were tried rarely.
    """
    n = Gather(counts, node)
    visits = Sum(n, axes=1, keepdims=true) + Where(Unsqueeze(node .!= root, axis=1), 1.0, 0.0)
    weight = (log((visits + c2 + 1.0) / c2) + c1) .* sqrt(visits)
    q = Gather(totals, node) ./ max(n, 1.0)
    span = Unsqueeze(high - low, axis=1)
    q = Where(span .> 0.0, (q .- Unsqueeze(low, axis=1)) ./ span, q)
    q = Where(n .> 0.0, Gather(rewards, node) + discount * q, 0.0)
    action = ArgMax(q + weight .* Gather(priors, node) ./ (n + 1.0); axis=1)
}

layer Search(latent: [N, C, H, W], prior: [N, A]; simulate: layer, simulations: int,
             discount: float = 1.0, two_players: bool = false, c1: float = 1.25,
             c2: float = 19652.0) -> (visits: [N, A], value: [N]) {
    """
    Monte Carlo tree search in the learned model. `simulate` maps a state and an action to the next
    state, the reward, the policy and the value there. Every simulation walks down from the root
    along the best scores to an action not tried yet, evaluates it and adds the value to all edges
    of the path. The tables hold the nodes of all `N` trees, `slots` per tree; an edge is a node
    and an action. Values of edges are those for the player who chose the action.
    """
    let slots = simulations + 1
    let sign = ifelse(two_players, -1.0, 1.0)
    let choose = Choose(; discount, c1, c2)
    all = arange(N * slots)
    root = arange(N) * slots
    first = Unsqueeze(root, axis=1)
    latents = ScatterND(zeros([N * slots, C, H, W]), first, latent)
    priors = ScatterND(zeros([N * slots, A]), first, prior)
    counts = zeros([N * slots, A])                              # visits N(s, a)
    totals = zeros([N * slots, A])                              # N(s, a) Q(s, a)
    rewards = zeros([N * slots, A])
    children = Expand(Unsqueeze(all, axis=1), [N * slots, A])   # the node itself: not tried yet
    parents = all                                               # node and action that led here
    moves = all - all
    gained = zeros([N])
    low = full([N], ifelse(two_players, -1.0, inf))
    high = full([N], ifelse(two_players, 1.0, -inf))
    scan k in arange(simulations) {
        # selection
        node = root
        action = choose(node, root, counts, totals, rewards, priors, low, high)
        next = At(children, node, action)
        while Any(next .!= node), max=slots {
            node = next
            action = choose(node, root, counts, totals, rewards, priors, low, high)
            next = At(children, node, action)
        }
        # expansion
        leaf = root .+ k .+ 1
        (state_there, reward, policy, leaf_value) = simulate(Gather(latents, node), action)
        edge = Stack(node, action; axis=1)
        slot = Unsqueeze(leaf, axis=1)
        latents = ScatterND(latents, slot, state_there)
        priors = ScatterND(priors, slot, policy)
        rewards = ScatterND(rewards, edge, reward)
        children = ScatterND(children, edge, leaf)
        parents = ScatterND(parents, slot, node)
        moves = ScatterND(moves, slot, action)
        # backup
        gain = leaf_value
        node = leaf
        while Any(node .!= root), max=slots {
            on_path = node .!= root
            up = Gather(parents, node)
            move = Gather(moves, node)
            edge = Stack(up, move; axis=1)
            q = sign * gain
            totals = ScatterND(totals, edge, Where(on_path, q, 0.0); reduction=:add)
            counts = ScatterND(counts, edge, Where(on_path, 1.0, 0.0); reduction=:add)
            mean = At(totals, up, move) ./ max(At(counts, up, move), 1.0)
            low = min(low, Where(on_path, mean, inf))
            high = max(high, Where(on_path, mean, -inf))
            gain = Where(on_path, At(rewards, up, move) + discount * q, gain)
            node = up
        }
        gained = gained + gain
        mean = gained ./ Sum(Gather(counts, root), axes=1)
        low = min(low, mean)
        high = max(high, mean)
    }
    visits = Gather(counts, root)
    value = gained / simulations
}

# --- Atari ---

layer Heads(latent: [N, C, H, W]; actions: int, bins: int, hidden: int)
    -> (policy: [N, actions], value: [N]) {
    """Prediction function for Atari: policy, and value as a distribution."""
    policy = Softmax(Linear(Flatten(ConvBlock(latent; filters=2, kernel=1)), out=actions))
    h = ReLU(Linear(Flatten(ConvBlock(latent; filters=1, kernel=1)), out=hidden))
    value = Scalar(Linear(h, out=bins))
}

layer AtariStep(latent: [N, C, H, W], @dtype(:int64) action: [N];
                predict: layer, actions: int, blocks: int, bins: int, hidden: int)
    -> (next: [N, C, H, W], reward: [N], policy: [N, actions], value: [N]) {
    """Dynamics function, with one plane per action, and the prediction for the new state."""
    chosen = Where(Unsqueeze(action, axis=1) .== arange(actions), 1.0, 0.0)
    planes = Expand(Reshape(chosen, [N, actions, 1, 1]), [N, actions, H, W])
    x = Blocks(ConvBlock(Concat(latent, planes, axis=1); filters=C); count=blocks)
    h = ReLU(Linear(Flatten(ConvBlock(x; filters=1, kernel=1)), out=hidden))
    reward = Scalar(Linear(h, out=bins))
    next = Rescale(x)
    (policy, value) = predict(next)
}

model MuZeroAtari(frames: [N, 32, 3, 96, 96], last_actions: [N, 32]; actions: int = 18,
                  filters: int = 256, blocks: int = 16, bins: int = 601, hidden: int = 256,
                  simulations: int = 50, discount: float = 0.997)
    -> (action: [N], visits: [N, actions], value: [N], prior: [N, actions]) {
    """
    MuZero for Atari games: the last 32 screens (0..1) and the 32 actions that led to them become a
    hidden state of 6x6, in which the search runs. The action is the one tried most often; in
    training it is drawn in proportion to the visits.
    """
    let half = filters ÷ 2
    let predict = Heads(; actions, bins, hidden)
    let simulate = AtariStep(; predict, actions, blocks, bins, hidden)
    before = Expand(Reshape(last_actions / 18.0, [N, 32, 1, 1]), [N, 32, 96, 96])
    x = Concat(Rearrange(frames, [N, T, C, H, W], [N, (T, C), H, W]), before; axis=1)
    x = Blocks(ConvBlock(x; filters=half, stride=2); count=2)
    x = Blocks(ConvBlock(x; filters, stride=2); count=3)
    x = Blocks(AvgPool(x, kernel=3, stride=2, pad=1, count_pad=true); count=3)
    x = Blocks(AvgPool(x, kernel=3, stride=2, pad=1, count_pad=true); count=blocks)
    latent = Rescale(x)
    (prior, _) = predict(latent)
    (visits, value) = Search(latent, prior; simulate, simulations, discount)
    action = ArgMax(visits; axis=1)
}

# --- board games ---

layer BoardHeads(latent: [N, C, H, W]; moves: int, hidden: int) -> (policy: [N, moves], value: [N]) {
    """The heads of AlphaZero for Go: policy, and the expected outcome in -1..1."""
    policy = Softmax(Linear(Flatten(ConvBlock(latent; filters=2, kernel=1)), out=moves))
    h = ReLU(Linear(Flatten(ConvBlock(latent; filters=1, kernel=1)), out=hidden))
    value = Squeeze(Tanh(Linear(h, out=1)), axis=1)
}

layer BoardStep(latent: [N, C, H, W], @dtype(:int64) action: [N]; predict: layer, blocks: int)
    -> (next: [N, C, H, W], reward: [N], policy: [N, moves], value: [N]) {
    """
    Dynamics function for Go: the stone is a one in a plane of zeros, a pass is all zeros. There
    are no rewards before the end of the game.
    """
    let moves = H * W + 1
    stone = Where(Unsqueeze(action, axis=1) .== arange(H * W), 1.0, 0.0)
    x = Concat(latent, Reshape(stone, [N, 1, H, W]), axis=1)
    next = Rescale(Blocks(ConvBlock(x; filters=C); count=blocks))
    reward = zeros([N])
    (policy, value) = predict(next)
}

model MuZeroGo(board: [N, planes, size, size], legal: [N, moves]; planes: int = 17, size: int = 19,
               moves: int = size * size + 1, filters: int = 256, blocks: int = 16, hidden: int = 256,
               simulations: int = 800)
    -> (action: [N], visits: [N, moves], value: [N], prior: [N, moves]) {
    """
    MuZero for Go: `board` as in AlphaGo Zero, `legal` is 1 for the moves the rules allow now. The
    rules are used nowhere else; within the search every move is possible.
    """
    let predict = BoardHeads(; moves, hidden)
    let simulate = BoardStep(; predict, blocks)
    latent = Rescale(Blocks(ConvBlock(board; filters); count=blocks))
    (policy, _) = predict(latent)
    allowed = policy .* legal
    prior = allowed ./ Sum(allowed, axes=1, keepdims=true)
    (visits, value) = Search(latent, prior; simulate, simulations, two_players=true)
    action = ArgMax(visits; axis=1)
}

# --- a small network for Atari ---

layer SmallHead(x: [N, C, H, W]; out: int) -> (logits: [N, out]) {
    """A head with 16 planes and 32 units, batch normalization in between."""
    h = Flatten(ReLU(BatchNorm(Conv(x, out=16, kernel=1))))
    logits = Linear(ReLU(BatchNorm(Linear(h, out=32))); out)
}

layer SmallHeads(latent: [N, C, H, W]; actions: int, bins: int) -> (policy: [N, actions], value: [N]) {
    """Prediction function with a residual block of its own."""
    x = ResidualBlock(latent)
    value = Scalar(SmallHead(x; out=bins))
    policy = Softmax(SmallHead(x; out=actions))
}

layer SmallStep(latent: [N, C, H, W], @dtype(:int64) action: [N]; predict: layer, actions: int, bins: int)
    -> (next: [N, C, H, W], reward: [N], policy: [N, actions], value: [N]) {
    """Dynamics function that predicts the change of the hidden state."""
    chosen = Where(Unsqueeze(action, axis=1) .== arange(actions), 1.0, 0.0)
    planes = Expand(Reshape(chosen, [N, actions, 1, 1]), [N, actions, H, W])
    change = BatchNorm(Conv(Concat(latent, planes, axis=1), out=C, kernel=3, pad=:same, use_bias=false))
    x = ResidualBlock(ReLU(change + latent))
    reward = Scalar(SmallHead(x; out=bins))
    next = Rescale(x)
    (policy, value) = predict(next)
}

model MuZeroSmall(frames: [N, 4, 96, 96]; actions: int = 6, filters: int = 64, bins: int = 601,
                  simulations: int = 50, discount: float = 0.997)
    -> (action: [N], visits: [N, actions], value: [N], prior: [N, actions]) {
    """
    The network of EfficientZero and LightZero for one GPU: the last four screens in gray, 64 filters
    and one residual block per function.
    """
    let half = filters ÷ 2
    let predict = SmallHeads(; actions, bins)
    let simulate = SmallStep(; predict, actions, bins)
    x = ResidualBlock(ConvBlock(frames; filters=half, stride=2))
    h = BatchNorm(Conv(ConvBlock(x; filters, stride=2), out=filters, kernel=3, pad=:same, use_bias=false))
    x = ReLU(h + Conv(x, out=filters, kernel=3, stride=2, pad=1, use_bias=false))
    x = AvgPool(ResidualBlock(x), kernel=3, stride=2, pad=1, count_pad=true)
    x = AvgPool(ResidualBlock(x), kernel=3, stride=2, pad=1, count_pad=true)
    latent = Rescale(ResidualBlock(x))
    (prior, _) = predict(latent)
    (visits, value) = Search(latent, prior; simulate, simulations, discount)
    action = ArgMax(visits; axis=1)
}
```

- **Fidelity:** simplified, since the paper leaves details of the networks open. The heads have the
  sizes of AlphaZero (2 planes for the policy, 1 plane and 256 units for value and reward), and
  pooling is padded by one place that counts as zero, as in LightZero. The search is complete and
  follows the official pseudocode. Left out: training, and the noise added to the policy at the root
  during training.
- **Search:** of actions with equal scores the first is taken, in the pseudocode the last. In
  `MuZeroGo` values are those of the player who moves, as in AlphaZero; the pseudocode leaves this
  open.
- **Checked:** the search against a transcription of the pseudocode that builds the tree node by
  node: equal numbers of visits for every action in all 24 trees, up to 41 levels deep, and values
  within 5e-6 of their size, for Go within 4e-7. `MuZeroAtari` and `MuZeroGo` had random weights, 16
  and 12 filters, 40 and 100 simulations and a board of 5x5; `MuZeroSmall` the released weights of
  LightZero for Pong.
- **Played:** `MuZeroSmall` with these weights, search included, won 4 games of Pong with 20, 19, 21
  and 19 points.
- **Parameters:** 46,861,532 for `MuZeroAtari`, 38,769,253 for `MuZeroGo`, 602,792 for
  `MuZeroSmall`, as in the checkpoint without the layers that only training uses. The paper gives
  none.
- **Std ops:** `ReLU`, `BatchNorm`, `Conv`, `Min`, `Max`, `max`, `Softmax`, `arange`, `sqrt`, `abs`,
  `sign`, `GatherElements`, `Gather`, `Unsqueeze`, `Sum`, `Where`, `log`, `ArgMax`, `ScatterND`,
  `zeros`, `Expand`, `full`, `Any`, `Stack`, `min`, `Linear`, `Flatten`, `Reshape`, `Concat`,
  `Rearrange`, `AvgPool`, `Squeeze`, `Tanh`.
- **Local layers:** `ConvBlock`, `ResidualBlock`, `Blocks`, `Rescale`, `Scalar`, `At`, `Choose`,
  `Search`, `Heads`, `AtariStep`, `BoardHeads`, `BoardStep`, `SmallHead`, `SmallHeads`, `SmallStep`.
- **ONNX:** exports with `sinnd-onnx`, 273 nodes for `MuZeroAtari`, 183 for `MuZeroGo` and 138 for
  `MuZeroSmall`. Run the export with one thread in onnxruntime, which may add up the values of the
  tree wrongly on several.

## References

- **Paper:** Julian Schrittwieser, Ioannis Antonoglou, Thomas Hubert, Karen Simonyan, Laurent Sifre,
  Simon Schmitt, Arthur Guez, Edward Lockhart, Demis Hassabis, Thore Graepel, Timothy Lillicrap,
  David Silver, "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model", Nature 588,
  2020. <https://arxiv.org/abs/1911.08265>
- **Code:** no official release of the networks; pseudocode with the arXiv paper. DeepMind's search
  in JAX, <https://github.com/google-deepmind/mctx>
- **Reference implementation:** LightZero, <https://github.com/opendilab/LightZero>; EfficientZero,
  <https://github.com/YeWR/EfficientZero>
- **Further reading:** Thomas Hubert et al., "Learning and Planning in Complex Action Spaces", ICML
  2021, <https://arxiv.org/abs/2104.06303>; Julian Schrittwieser et al., "Online and Offline
  Reinforcement Learning by Planning with a Learned Model", NeurIPS 2021,
  <https://arxiv.org/abs/2104.06294>; Weirui Ye et al., "Mastering Atari Games with Limited Data",
  NeurIPS 2021, <https://arxiv.org/abs/2111.00210>; Ivo Danihelka et al., "Policy improvement by
  planning with Gumbel", ICLR 2022, <https://openreview.net/forum?id=bERaNdoegnO>; Amol Mandhane et
  al., "MuZero with Self-competition for Rate Control in VP9 Video Compression", 2022,
  <https://arxiv.org/abs/2202.06626>; Yazhe Niu et al., "LightZero: A Unified Benchmark for Monte
  Carlo Tree Search in General Sequential Decision Scenarios", NeurIPS 2023,
  <https://arxiv.org/abs/2310.08348>
