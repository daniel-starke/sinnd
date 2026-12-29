---
name: AlphaStar
authors: [Oriol Vinyals, Igor Babuschkin, Wojciech M. Czarnecki, Michaël Mathieu, Andrew Dudzik, et al.]
organization: [DeepMind]
published: 2019-01-24
venue: Nature 2019
field: reinforcement-learning
fields: [sequence]
tags: [reinforcement-learning, imitation-learning, multi-agent, league-training, transformer, lstm, pointer-network, autoregressive, starcraft]
parameters:
  At play: 55M
  With the value networks: 139M
sinnd: simplified
---

# AlphaStar

AlphaStar plays the real-time strategy game StarCraft II. It learned from human games and then in a
league of agents that play against each other, and reached Grandmaster level with all three races,
above 99.8% of the ranked human players.

## Purpose and applications

StarCraft II is hard for a program: much of the map is hidden, a game takes thousands of steps, and
an order consists of several parts, such as which units go where. There is also no single best
strategy; every plan has another that beats it.

AlphaStar was built to solve this with general methods and under conditions close to those of a
person, with delays and a limited number of actions. Its league is a well-known example of learning
by playing against many different opponents.

## Key innovations

- **Scatter connections**: what the network knows about a unit is written into the map at the place
  where the unit stands, so lists and maps meet. In the ablation of the paper this raised the wins
  of the imitating agent against the built-in Elite bot from 71% to 87%.
- **An order part by part**: first the kind of action, then the delay, whether to queue it, the
  units, and the target. Each part is drawn with knowledge of the earlier ones.
- **Units by pointing**: a recurrent [pointer network](pointer-network.md) selects up to 64 units
  one after the other.
- **A strategy as input**: the first 20 buildings and units and the statistics of a human game tell
  the agent what to play. This keeps it from forgetting rare strategies.
- **League training**: main agents play against all earlier agents, preferring those they lose to.
  Exploiters look for the weaknesses of the main agents or of the whole league.
- **Values from both sides**: in training only, the value networks also see what the opponent sees.

## Architecture

| Stage | Operation | Output shape |
|---|---|---|
| Entities | up to 512 units and buildings, transformer with 3 layers | `[N, 512, 256]`, mean `[N, 256]` |
| Map | 20 planes and the scattered units, 3 convolutions with stride 2, 4 residual blocks | `[N, 128, 16, 16]`, `[N, 256]` |
| Numbers | resources, upgrades, time, last action, strategy; a small layer for each | `[N, 1248]` |
| Memory | LSTM with 3 layers and normalized gates | `[N, 384]` |
| Action | 16 residual blocks, one of 564 kinds | `[N, 564]` |
| Delay, queue | small networks | `[N, 128]`, `[N, 2]` |
| Units | pointer network over the entities, up to 64 times | `[N, 64, 513]` |
| Target unit | pointer over the entities | `[N, 512]` |
| Target place | 4 residual blocks on the map, enlarged 16 times | `[N, 256, 256]` |

A vector of 1,024 values, the autoregressive embedding, carries the choices from head to head: every
head reads it and adds its own choice. Some of the numbers, among them the strategy and the actions
that are possible, also form a context that opens and closes the gates of the action head.

All parts are drawn at random with a temperature of 0.8, which prefers likely choices; the delay is
drawn with 1.0.

## Features

- **Input:** lists and maps from the interface of the game, not the picture on the screen.
- **Output:** a complete order and the time until the next look.
- **Memory:** the state of the LSTM over the whole game.
- **Limits:** the camera, delays and the number of actions per minute are similar to those of
  people.
- **Checkpoints:** none by the authors, who published replays, pseudocode and a description of the
  network. DI-star, an independent agent of similar design, has weights for Zerg.

## Compute and data

- **Imitation:** 971,000 human games of the best 22% of the players, then 16,000 won games of very
  strong ones. This agent already plays better than 84% of the players.
- **League:** 12 agents, each with 32 TPU v3 for 44 days and 16,000 games at the same time; almost
  900 different players came out of it.
- **Rating on Battle.net:** 6,275 for Protoss, 6,048 for Terran and 5,835 for Zerg.
- **At play:** one consumer GPU.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| AlphaStar Supervised | 2019 | imitation only; rating 3,699 | — |
| mini-AlphaStar | 2021 | open reproduction in PyTorch, with smaller settings | — |
| DI-star | 2021 | open agent for Zerg against Zerg; pooling instead of strided convolutions, gated blocks, fewer actions | — |
| AlphaStar Unplugged | 2023 | learns from recorded games only; new network without LSTM, open code | — |

## Lineage

- **Predecessors:** [IMPALA](impala.md), [Pointer network](pointer-network.md),
  [Transformer](transformer.md), [LSTM](lstm.md), [AlphaGo](alphazero.md).
- **Successors:** AlphaStar Unplugged, DI-star.

## Strengths and weaknesses

### Strengths

- Handles lists, maps and numbers together.
- Can give orders with very many possible combinations.
- Robust against many strategies through the league.
- Fast enough for real time.

### Weaknesses

- Enormous effort for training.
- Needs human games to start with; without them it stays weak.
- Knows only one game, and much of its input was chosen by hand.
- Weights and the exact network are not published.

## SiNND

```sinnd
import std.nn

# --- parts ---

layer Embed(x: [B..., I]; out: int) -> (y: [B..., out]) {
    """A linear layer and ReLU, used for nearly every input."""
    y = ReLU(Linear(x; out))
}

layer OneHot(@dtype(:int64) index: [B...]; count: int) -> (y: [B..., count]) {
    """A vector with a 1 at the place `index`."""
    y = Where(Unsqueeze(index, axis=-1) .== arange(count), 1.0, 0.0)
}

layer Bits(@dtype(:float32) x: [B...]; count: int) -> (y: [B..., count]) {
    """The binary digits of a coordinate, the lowest first."""
    let places = for i in 0:count {
        yield 2.0^(i + 1)
    }
    part = Unsqueeze(x, axis=-1) ./ const(places)
    y = Where(part - floor(part) .>= 0.5, 1.0, 0.0)
}

layer Draw(logits: [N, K]; temperature: float = 0.8) -> (choice: [N]) {
    """A random choice; a temperature below 1 prefers the likely ones."""
    noise = -log(-log(max(random_uniform_like(logits), 1e-30)))
    choice = ArgMax(logits / temperature + noise; axis=1)
}

layer Glu(x: [N, D], context: [N, C]; out: int) -> (y: [N, out]) {
    """Gated linear unit: the context decides which values of `x` pass."""
    y = Linear(Sigmoid(Linear(context, out=D)) .* x; out)
}

layer Transformer(x: [N, L, D], known: [N, L]; layers: int, heads: int, head_dim: int, hidden: int)
    -> (y: [N, L, D]) {
    """Attention between all entries that exist, and a feed-forward network."""
    hide = Unsqueeze(Unsqueeze(Where(known .> 0.5, 0.0, -1e9), axis=1), axis=1)
    mask = Expand(hide, [N, 1, L, L])
    let width = heads * head_dim
    for _ in 0:layers {
        h = LayerNorm(x)
        h = ScaledDotProductAttention(Linear(h, out=width), Linear(h, out=width),
                                      Linear(h, out=width), mask; heads)
        x = x + Linear(h, out=D)
        x = x + MLP(LayerNorm(x); hidden, act=ReLU)
    }
    y = x
}

layer AverageKnown(x: [N, L, D], known: [N, L]) -> (y: [N, D]) {
    """Mean over the entries that exist."""
    y = Sum(x .* Unsqueeze(known, axis=2), axes=1) ./ max(Sum(known, axes=1, keepdims=true), 1.0)
}

# --- encoders ---

layer EntityEncoder(entities: [N, E, F], known: [N, E]; dim: int)
    -> (summary: [N, dim], each: [N, E, dim]) {
    """One vector per unit or building, and one for all of them."""
    x = Transformer(Linear(entities, out=dim), known; layers=3, heads=2, head_dim=128, hidden=1024)
    each = Embed(ReLU(x); out=dim)
    summary = Embed(AverageKnown(x, known); out=dim)
}

layer Scatter(each: [N, E, D], known: [N, E], @dtype(:int64) at: [N, E, 2]; size: int, channels: int)
    -> (plane: [N, channels, size, size]) {
    """Scatter connection: what is known about an entity is added to the map at its place (x, y)."""
    v = Embed(each; out=channels) .* Unsqueeze(known, axis=2)
    cell = at[:, :, 1] * size + at[:, :, 0] .+ Unsqueeze(arange(N) * (size * size), axis=1)
    flat = SegmentReduce(Rearrange(v, [N, E, C], [(N, E), C]), Rearrange(cell, [N, E], [(N, E)]);
                         size=N * size * size)
    let Y = size
    let X = size
    plane = Rearrange(flat, [(N, Y, X), C], [N, C, Y, X])
}

layer SpatialEncoder(planes: [N, P, S, S], units: [N, U, S, S]; out: int)
    -> (summary: [N, out], skips: [4, N, 128, S / 8, S / 8]) {
    """The map, halved three times. The results of the residual blocks help to aim later."""
    x = ReLU(Conv(Concat(planes, units, axis=1), out=32, kernel=1))
    for channels in (64, 128, 128) {
        x = ReLU(Conv(x, out=channels, kernel=4, stride=2, pad=1))
    }
    skips = for _ in 0:4 {
        h = Conv(ReLU(x), out=128, kernel=3, pad=:same)
        x = x + Conv(ReLU(h), out=128, kernel=3, pad=:same)
        yield x
    }
    skips = Stack(skips..., axis=0)
    summary = Embed(Flatten(x); out)
}

layer BuildOrder(@dtype(:int64) types: [N, B], @dtype(:int64) at: [N, B, 2]; unit_types: int,
                 out: int, bits: int = 8) -> (y: [N, out]) {
    """The first buildings and units of the strategy to follow, in order and with their places."""
    turn = Expand(OneHot(arange(B); count=B), [N, B, B])
    x = Concat(OneHot(types; count=unit_types), turn, Bits(at[:, :, 0]; count=bits),
               Bits(at[:, :, 1]; count=bits), axis=2)
    all = ones([N, B])
    x = Transformer(Linear(x, out=16), all; layers=3, heads=2, head_dim=8, hidden=32)
    y = Embed(AverageKnown(x, all); out)
}

layer ScalarEncoder(statistics: [N, S], @dtype(:int64) races: [N, 2], upgrades: [N, G],
                    enemy_upgrades: [N, G], time: [N], available: [N, A], unit_counts: [N, U],
                    @dtype(:int64) rating: [N], built: [N, U], effects: [N, V], researched: [N, G],
                    @dtype(:int64) order: [N, B], @dtype(:int64) order_at: [N, B, 2],
                    @dtype(:int64) last_delay: [N], @dtype(:int64) last_action: [N],
                    last_flags: [N, W])
    -> (all: [N, _], context: [N, _]) {
    """
    Numbers that describe the game, and the strategy to follow (`built`, `effects`, `researched`,
    `order`). `context` later decides which actions make sense at all.
    """
    race = Concat(ReLU(Embedding(races[:, 0], num=5, dim=32)),
                  ReLU(Embedding(races[:, 1], num=5, dim=32)), axis=1)
    possible = Embed(available; out=64)
    goal = Concat(Embed(built; out=32), Embed(effects; out=32), Embed(researched; out=32), axis=1)
    opening = BuildOrder(order, order_at; unit_types=U, out=64)
    context = Concat(race, possible, goal, opening, axis=1)
    all = Concat(context, Embed(log(statistics + 1.0); out=64), Embed(upgrades; out=128),
                 Embed(enemy_upgrades; out=128),
                 SinusoidalPositions(time; dim=64, order=:interleaved),
                 Embed(sqrt(unit_counts); out=64), ReLU(Embedding(rating, num=7, dim=64)),
                 ReLU(Embedding(last_delay, num=128, dim=64)),
                 ReLU(Embedding(last_action, num=A, dim=128)), Embed(last_flags; out=256), axis=1)
}

# --- memory ---

layer Core(x: [N, D], h: [L, N, H], c: [L, N, H])
    -> (y: [N, H], next_h: [L, N, H], next_c: [L, N, H]) {
    """Three LSTM layers whose gates are normalized. The only memory between the steps."""
    (next_h, next_c) = for i in 0:L {
        gates = LayerNorm(Linear(Concat(x, h[i], axis=1), out=4H))
        (input, forget, output, new) = Split(gates, (H, H, H, H), axis=1)
        memory = Sigmoid(forget) .* c[i] + Sigmoid(input) .* Tanh(new)
        x = Sigmoid(output) .* Tanh(memory)
        yield (x, memory)
    }
    y = x
    next_h = Stack(next_h..., axis=0)
    next_c = Stack(next_c..., axis=0)
}

# --- the parts of an action, each drawn with knowledge of the earlier ones ---

layer ActionType(y: [N, H], context: [N, C]; actions: int, dim: int)
    -> (logits: [N, actions], action: [N], ae: [N, dim]) {
    """What to do. `ae` is the autoregressive embedding, which collects all choices so far."""
    x = Linear(y, out=256)
    for _ in 0:16 {
        x = x + Linear(ReLU(LayerNorm(Linear(ReLU(LayerNorm(x)), out=256))), out=256)
    }
    logits = Glu(ReLU(x), context; out=actions)
    action = Draw(logits)
    ae = Glu(ReLU(Embedding(action, num=actions, dim=256)), context; out=dim)
    ae = ae + Glu(y, context; out=dim)
}

layer Choice(ae: [N, D]; count: int, temperature: float)
    -> (logits: [N, count], choice: [N], said: [N, D]) {
    """One of a few options: the delay until the next step, or whether to queue the order."""
    logits = Linear(Embed(Embed(ae; out=256); out=256), out=count)
    choice = Draw(logits; temperature)
    said = Linear(Embed(Embed(OneHot(choice; count); out=256); out=256), out=D)
}

layer SelectUnits(ae: [N, D], each: [N, E, V], known: [N, E], performer: [N, 256], selects: [N];
                  most: int) -> (logits: [N, most, E + 1], units: [N, most], next: [N, D]) {
    """
    A pointer network draws the units one by one, from the 2nd time on also the end of the
    selection (`E`). What was selected is added to the embedding, so later choices depend on it.
    """
    param stop: [32]
    keys = Linear(each, out=32)
    options = Concat(keys, Expand(stop, [N, 1, 32]), axis=1)
    let first = Linear(; out=256)
    let second = Linear(; out=32)
    let cell = LSTMCell(; hidden=32)
    let tell = Linear(; out=D)
    free = Concat(known, zeros([N, 1]), axis=1)
    end_only = OneHot(Expand(arange(E + 1, start=E), [N]); count=E + 1)
    active = selects
    h = zeros([N, 32])
    c = zeros([N, 32])
    next = ae
    (logits, units) = scan _ in arange(most), axis=0 {
        query = second(ReLU(first(next) + performer))
        (h, c) = cell(query, h, c)
        scores = Squeeze(options * Unsqueeze(h, axis=2), axis=2)
        scores = Where(free .> 0.5, scores, -1e9)
        choice = Where(active .> 0.5, Draw(scores), E)
        yield (scores, choice)
        chosen = OneHot(choice; count=E + 1)
        active = active .* (1.0 - chosen[:, E])
        # the mean over all entities of keys that are 0 except for the chosen one
        mean = Mean(Unsqueeze(chosen[:, 0:E], axis=2) .* keys, axes=1)
        next = next + tell(mean) .* Unsqueeze(active, axis=1)
        free = max(free - chosen, end_only)
    }
    logits = Rearrange(logits, [T, N, K], [N, T, K])
    units = Rearrange(units, [T, N], [N, T])
}

layer TargetUnit(ae: [N, D], each: [N, E, V], known: [N, E], performer: [N, 256])
    -> (logits: [N, E], target: [N]) {
    """Which unit the order is aimed at."""
    query = Linear(ReLU(Linear(ae, out=256) + performer), out=32)
    logits = Squeeze(Linear(each, out=32) * Unsqueeze(query, axis=2), axis=2)
    logits = Where(known .> 0.5, logits, -1e9)
    target = Draw(logits)
}

layer TargetPlace(ae: [N, D], skips: [K, N, C, S, S], visible: [N, 8S, 8S], near: [N])
    -> (logits: [N, 256S * S], place: [N]) {
    """
    Where the order is aimed at, on a grid twice as fine as the map. `ae` steers the blocks (FiLM)
    and their gates. Actions with `near` must stay inside the camera.
    """
    x = Concat(Reshape(ae, [N, D / (S * S), S, S]), skips[K - 1], axis=1)
    x = ReLU(Conv(ReLU(x), out=C, kernel=1))
    for i in 0:K {
        x = x + skips[K - 1 - i]
        (scale, shift, gate) = Split(Unsqueeze(Unsqueeze(Linear(ae, out=3C), axis=2), axis=3),
                                     (C, C, C), axis=1)
        z = scale .* Conv(ReLU(x), out=C, kernel=3, pad=:same) .+ shift
        x = x + Sigmoid(gate) .* Conv(ReLU(z), out=C, kernel=3, pad=:same)
    }
    for channels in (128, 64, 16) {
        x = ReLU(ConvTranspose(x, out=channels, kernel=4, stride=2, pad=1))
    }
    x = Flatten(ConvTranspose(x, out=1, kernel=4, stride=2, pad=1))
    inside = Flatten(Resize(Unsqueeze(visible, axis=1), scale=2))
    logits = Where(inside .+ (1.0 - Unsqueeze(near, axis=1)) .> 0.5, x, -1e9)
    place = Draw(logits)
}

# --- model ---

model AlphaStar(entities: [N, E, F], known: [N, E], @dtype(:int64) entity_at: [N, E, 2],
                planes: [N, P, S, S], statistics: [N, 10], @dtype(:int64) races: [N, 2],
                upgrades: [N, G], enemy_upgrades: [N, G], time: [N], available: [N, A],
                unit_counts: [N, U], @dtype(:int64) rating: [N], built: [N, U], effects: [N, V],
                researched: [N, G], @dtype(:int64) order: [N, B], @dtype(:int64) order_at: [N, B, 2],
                @dtype(:int64) last_delay: [N], @dtype(:int64) last_action: [N], last_flags: [N, 4],
                h: [3, N, H], c: [3, N, H], queueable: [A], selects: [A], near: [A],
                performers: [A, U]; E: int = 512, F: int = 3585, P: int = 20, S: int = 128,
                A: int = 564, U: int = 259, G: int = 320, V: int = 13, B: int = 20, H: int = 384,
                delays: int = 128, most: int = 64, dim: int = 1024)
    -> (action: [N], delay: [N], queued: [N], units: [N, most], target_unit: [N], target_place: [N],
        action_logits: [N, A], delay_logits: [N, delays], queued_logits: [N, 2],
        units_logits: [N, most, E + 1], target_unit_logits: [N, E], target_place_logits: [N, 4S * S],
        next_h: [3, N, H], next_c: [3, N, H]) {
    """
    One step of the policy: from up to `E` visible units and buildings, the map, the state of the
    game and the strategy to follow to a complete order. `planes[:, 0]` is 1 inside the camera.
    `queueable`, `selects`, `near` and `performers` are rules of the game: which actions can be
    queued, need units, must be close, and which types of unit carry them out.
    """
    (all_entities, each) = EntityEncoder(entities, known; dim=256)
    (all_map, skips) = SpatialEncoder(planes, Scatter(each, known, entity_at; size=S, channels=32);
                                      out=256)
    (scalars, context) = ScalarEncoder(statistics, races, upgrades, enemy_upgrades, time, available,
                                       unit_counts, rating, built, effects, researched, order,
                                       order_at, last_delay, last_action, last_flags)
    (y, next_h, next_c) = Core(Concat(all_entities, all_map, scalars, axis=1), h, c)
    (action_logits, action, ae) = ActionType(y, context; actions=A, dim)
    (delay_logits, delay, said) = Choice(ae; count=delays, temperature=1.0)
    ae = ae + said
    (queued_logits, queued, said) = Choice(ae; count=2, temperature=0.8)
    ae = ae + said .* Unsqueeze(Gather(queueable, action), axis=1)
    who = Gather(performers, action)
    (units_logits, units, ae) = SelectUnits(ae, each, known, Embed(who; out=256),
                                            Gather(selects, action); most)
    (target_unit_logits, target_unit) = TargetUnit(ae, each, known, Embed(who; out=256))
    (target_place_logits, target_place) = TargetPlace(ae, skips, planes[:, 0], Gather(near, action))
}
```

- **Fidelity:** simplified: the network at play after the text description that the authors
  published with the paper, with all heads and the random choices. Left out: the value networks,
  training, and the encoding of the raw data of the units into numbers.
- **Open details:** the text does not say where the transformer and the residual blocks are
  normalized, how the gates of the location head work, and how large the layers for unit counts and
  the build order are. The block normalizes in front, as DeepMind's later open code does, lets the
  embedding set scale, shift and gate of each block, and uses 64 values.
- **Size:** 28,063,319 parameters, about half of the 55M in the paper. The text cannot explain the
  rest.
- **Rules of the game** are inputs: which actions can be queued, need units, must stay inside the
  camera, and which units carry them out. The text gives the camera only as an example of invalid
  places.
- **Selection:** `units` holds the numbers of the selected entities, and 512 for none. Choosing to
  stop is possible from the second time on. After each choice the text takes the mean over all
  entities, of which only the selected one counts, so its key is divided by their number.
- **Checked:** against a separate transcription of the text with random weights, one game at a time
  as the text tells it: in 10 games at three sizes all six choices are equal for the same random
  numbers, and all scores agree within 6e-6 of the largest one, also with 512 entities and 64
  selected units.
- **Input sizes:** 564 actions, 259 types of units and 13 effects are those of the game's interface
  PySC2; 3,585 values per entity and 320 upgrades are taken from mini-AlphaStar.
- **Std ops:** `ReLU`, `Linear`, `Where`, `Unsqueeze`, `arange`, `const`, `floor`, `log`, `max`,
  `random_uniform_like`, `ArgMax`, `Sigmoid`, `Expand`, `LayerNorm`, `ScaledDotProductAttention`,
  `MLP`, `Sum`, `SegmentReduce`, `Rearrange`, `Conv`, `Concat`, `Stack`, `Flatten`, `ones`,
  `Embedding`, `SinusoidalPositions`, `sqrt`, `Split`, `Tanh`, `LSTMCell`, `zeros`, `Squeeze`,
  `Mean`, `Reshape`, `ConvTranspose`, `Resize`, `Gather`.
- **Local layers:** `Embed`, `OneHot`, `Bits`, `Draw`, `Glu`, `Transformer`, `AverageKnown`,
  `EntityEncoder`, `Scatter`, `SpatialEncoder`, `BuildOrder`, `ScalarEncoder`, `Core`, `ActionType`,
  `Choice`, `SelectUnits`, `TargetUnit`, `TargetPlace`.
- **ONNX:** exports with `sinnd-onnx`, 801 nodes. onnxruntime draws the random numbers in the loop
  over the units only up to opset 21 (`--opset 21`).

## References

- **Paper:** Oriol Vinyals, Igor Babuschkin, Wojciech M. Czarnecki, Michaël Mathieu, Andrew Dudzik
  et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 575,
  2019. <https://doi.org/10.1038/s41586-019-1724-z>; the description of the network is in its
  supplementary data
- **Announcement:**
  <https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/>
- **Code:** <https://github.com/google-deepmind/alphastar> (AlphaStar Unplugged)
- **Reference implementation:** <https://github.com/liuruoze/mini-AlphaStar>,
  <https://github.com/opendilab/DI-star>
- **Further reading:** Ruo-Ze Liu et al., "An Introduction of mini-AlphaStar", 2021,
  <https://arxiv.org/abs/2104.06890>; Michaël Mathieu et al., "AlphaStar Unplugged: Large-Scale
  Offline Reinforcement Learning", 2023, <https://arxiv.org/abs/2308.03526>
