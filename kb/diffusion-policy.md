---
name: Diffusion Policy
authors: [Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, et al.]
organization: [Columbia University, Toyota Research Institute, MIT, Stanford University]
published: 2023-03-07
venue: RSS 2023
field: robotics
fields: [reinforcement-learning]
tags: [imitation-learning, diffusion, ddpm, ddim, u-net, transformer, film, spatial-softmax, action-chunking, robot-manipulation]
parameters:
  CNN, Push-T from images: 263M
  Transformer, Push-T from images: 20.2M
license: MIT
sinnd: faithful
---

# Diffusion Policy

Diffusion Policy lets a robot act the way image generators draw: it starts with noise and removes it
step by step until a short plan of movements is left. Trained on demonstrations alone, it beat
earlier imitation methods by 47% on average over 15 tasks.

## Purpose and applications

People solve the same task in different ways: they push a block from the left or from the right. A
network trained to copy them with a squared error learns the average, which is often wrong. Mixtures
of a few normal distributions, classes of actions and energy-based policies help, but are coarse or
hard to train.

Diffusion models can represent any such distribution and train with a simple squared error on the
noise. The paper shows how to use them for control from images, at the speed a real robot needs. It
is one of the standard baselines for robot learning, and its idea lives on in the action heads of
larger models such as [π0](pi0.md).

## Key innovations

- **Actions by denoising**: the policy draws from the distribution of all plans that people might
  follow in this situation, and commits to one of them.
- **Plans, not single actions**: it predicts 16 steps, carries out 8 and plans again. That keeps
  movements consistent and still lets the robot react.
- **The image is a condition**: only actions are diffused. The images are encoded once per plan, not
  in every denoising step.
- **Two networks**: a convolutional one over time, conditioned by scaling and shifting its channels
  (FiLM), works well almost everywhere; a transformer follows actions that change quickly better,
  but is harder to tune.
- **An image encoder trained along**: a ResNet-18 from scratch, with the mean place of each feature
  map (spatial softmax) instead of pooling, and group instead of batch normalization.

## Architecture

Reference variant: the convolutional policy for Push-T, where a round tool pushes a T-shaped block
into place.

| Stage | Operation | Output shape |
|---|---|---|
| Input | the last 2 images and positions of the tool | `[N, 2, 3, 96, 96]`, `[N, 2, 2]` |
| Image encoder | middle of 84x84, ResNet-18, 32 maps, mean place of each, linear layer | `[N, 2, 64]` |
| Condition | images, positions and an embedding of the denoising step | `[N, 260]` |
| Down | 3 levels with 512, 1,024 and 2,048 channels, 2 blocks each, length 16, 8, 4 | `[N, 2048, 4]` |
| Middle | 2 blocks | `[N, 2048, 4]` |
| Up | 2 levels that also read the result of the same level on the way down | `[N, 512, 16]` |
| Noise | convolutions | `[N, 16, 2]` |

A block has two convolutions of size 5 with group normalization and Mish. In between, a linear layer
turns the condition into a factor and an offset for each channel. The network runs once per
denoising step: 100 times with DDPM, or 8 to 16 times with DDIM, which skips steps and adds no new
noise. The result of every step is limited to -1..1.

**Transformer:** each action of the plan is a token. 8 blocks of width 256 attend to the earlier
actions and to the encoded observation, whose first token tells the denoising step.

## Features

- **Input:** images from one or more cameras and the position of the robot, or only numbers that
  describe the scene.
- **Output:** a plan of positions or velocities; positions work better here, unlike for most earlier
  methods.
- **Speed:** 0.1 s per plan on an RTX 3080 with 10 denoising steps.
- **Randomness:** the same situation can lead to different plans.
- **Checkpoints:** the authors publish theirs for all simulated tasks; LeRobot has its own for
  Push-T.

## Compute and data

- **Training data:** 200 demonstrations per simulated task, 136 for pushing with a real robot, 90
  for pouring and for spreading sauce, 250 for flipping a mug.
- **Training:** 3,000 epochs from images, 4,500 from numbers. The weights are averaged over the
  training.
- **Push-T from images**, coverage of the target, best and mean of the last 10 checkpoints: CNN 0.91
  / 0.84, transformer 0.78 / 0.66, IBC 0.75 / 0.64, LSTM with a mixture 0.69 / 0.54.
- **Tool hanging from images**, success: CNN 95% / 73%, LSTM with a mixture 68% / 49%.
- **Push-T with a real robot:** 95% success and an overlap of 0.80, people reach 0.84. The LSTM
  solves 20%, IBC nothing.
- **Mug flipping:** 90% of 20 trials.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| From numbers | 2023 | positions of the objects instead of images | — |
| Smaller CNN | 2023 | 256, 512 and 1,024 channels, 67M parameters; used on the real robots | — |
| ACT | 2023 | plans with a transformer and a variational autoencoder, in a single pass | [ACT](act.md) |
| Universal Manipulation Interface | 2024 | demonstrations with a hand-held gripper instead of a robot | — |
| 3D Diffusion Policy | 2024 | reads a point cloud with a small network; 10 demonstrations per task are often enough | — |
| π0 | 2024 | flow matching in the action part of a vision-language model | [π0](pi0.md) |

## Lineage

- **Predecessors:** [DDPM](ddpm.md), Diffuser (planning with diffusion), implicit behavioral
  cloning, [ResNet](resnet.md), [U-Net](u-net.md).
- **Successors:** Universal Manipulation Interface, 3D Diffusion Policy, [π0](pi0.md).

## Strengths and weaknesses

### Strengths

- Handles tasks with several equally good solutions.
- Trains stably, with nearly the same settings for all tasks.
- Good with many joints and long plans.
- Tolerates delays, since plans are longer than what is carried out.

### Weaknesses

- Many passes per plan; slower than methods that need only one.
- Learns one task per model, without language.
- Only as good as the demonstrations; it cannot improve on them.
- The convolutional network smooths out quick changes, as in velocity control.

## SiNND

```sinnd
import std.nn

# --- what the robot sees ---

layer ResidualBlock(x: [N, C, H, W]; out: int, stride: int = 1) -> (y: [N, out, _, _]) {
    """Block of ResNet-18 with group normalization: averaged weights and batch norm do not mix."""
    y = ReLU(GroupNorm(Conv(x; out, kernel=3, stride, pad=1, use_bias=false); groups=out ÷ 16))
    y = GroupNorm(Conv(y; out, kernel=3, pad=:same, use_bias=false); groups=out ÷ 16)
    if stride > 1 {
        x = GroupNorm(Conv(x; out, kernel=1, stride, use_bias=false); groups=out ÷ 16)
    }
    y = ReLU(y + x)
}

layer SpatialSoftmax(x: [N, C, H, W]; points: int) -> (places: [N, 2points]) {
    """The mean place of each of `points` maps, across and down in -1..1, instead of pooling."""
    p = Softmax(Flatten(Conv(x, out=points, kernel=1); axis=2))
    p = Reshape(p, [N, points, H, W])
    across = Sum(p, axes=2) * (arange(W, step=1.0) * (2.0 / (W - 1)) - 1.0)
    down = Sum(p, axes=3) * (arange(H, step=1.0) * (2.0 / (H - 1)) - 1.0)
    places = Flatten(Stack(across, down; axis=2))
}

layer Observation(images: [N, T, 3, H, W], position: [N, T, P]; crop: (int, int), points: int)
    -> (features: [N, T, 2points + P]) {
    """The middle of each image through a ResNet-18, together with the position of the robot."""
    let top = (H - crop[0]) ÷ 2
    let left = (W - crop[1]) ÷ 2
    x = Rearrange(images, [N, T, C, H, W], [(N, T), C, H, W])
    x = x[:, :, top:top + crop[0], left:left + crop[1]]
    x = ReLU(GroupNorm(Conv(x, out=64, kernel=7, stride=2, pad=3, use_bias=false); groups=4))
    x = MaxPool(x, kernel=3, stride=2, pad=1)
    for i in 0:4 {
        x = ResidualBlock(x; out=64 * 2^i, stride=ifelse(i > 0, 2, 1))
        x = ResidualBlock(x; out=64 * 2^i)
    }
    x = ReLU(Linear(SpatialSoftmax(x; points), out=2points))
    features = Concat(Rearrange(x, [(N, T), V], [N, T, V]), position, axis=2)
}

# --- networks that find the noise in a plan ---

layer ConvBlock(x: [N, C, L]; out: int) -> (y: [N, out, L]) {
    """Convolution along the time, group normalization, Mish."""
    y = Mish(GroupNorm(Conv(x; out, kernel=5, pad=:same); groups=8))
}

layer FilmBlock(x: [N, C, L], condition: [N, E]; out: int) -> (y: [N, out, L]) {
    """Two convolutions; in between, the condition scales and shifts every channel (FiLM)."""
    y = ConvBlock(x; out)
    (scale, shift) = Split(Linear(Mish(condition), out=2out), (out, out), axis=1)
    y = ConvBlock(Unsqueeze(scale, axis=2) .* y .+ Unsqueeze(shift, axis=2); out)
    if C != out {
        x = Conv(x; out, kernel=1)
    }
    y = y + x
}

layer UNet(plan: [N, L, A], t: [N], features: [N, T, V]; widths: (int...), step_dim: int)
    -> (noise: [N, L, A]) {
    """The convolutional network: the plan is an image with one dimension, the time."""
    let depth = len(widths)
    step = TimestepEmbedding(t; dim=step_dim, order=:sin_cos, shift=1.0)
    step = Linear(Mish(Linear(step, out=4step_dim)), out=step_dim)
    condition = Concat(step, Flatten(features), axis=1)
    x = Rearrange(plan, [N, L, A], [N, A, L])
    skips = for i in 0:depth {
        if i > 0 {
            x = Conv(x, out=widths[i - 1], kernel=3, stride=2, pad=1)
        }
        x = FilmBlock(FilmBlock(x, condition; out=widths[i]), condition; out=widths[i])
        yield x
    }
    x = FilmBlock(x, condition; out=widths[depth - 1])
    x = FilmBlock(x, condition; out=widths[depth - 1])
    for i in 1:depth {
        let out = widths[depth - 1 - i]
        x = Concat(x, skips[depth - i], axis=1)
        x = FilmBlock(FilmBlock(x, condition; out), condition; out)
        x = ConvTranspose(x; out, kernel=4, stride=2, pad=1)
    }
    x = Conv(ConvBlock(x; out=widths[0]), out=A, kernel=1)
    noise = Rearrange(x, [N, A, L], [N, L, A])
}

layer NoiseTransformer(plan: [N, L, A], t: [N], features: [N, T, V]; dim: int, layers: int,
                       heads: int) -> (noise: [N, L, A]) {
    """
    The transformer: one token per action. Each sees the earlier ones, the step `t` and, through
    cross-attention, the observations up to its own time.
    """
    param places: [L, dim]
    param memory_places: [T + 1, dim]
    x = Linear(plan, out=dim) .+ places
    step = TimestepEmbedding(t; dim, order=:sin_cos, shift=1.0)
    memory = Concat(Unsqueeze(step, axis=1), Linear(features, out=dim), axis=1) .+ memory_places
    memory = MLP(memory; act=Mish)
    seen = Unsqueeze(arange(L), axis=1) .>= arange(T + 1) - 1
    mask = Where(seen, 0.0, -1e9)
    for _ in 0:layers {
        x = x + MultiHeadAttention(LayerNorm(x); heads, causal=true)
        x = x + MultiHeadAttention(LayerNorm(x), memory, mask; heads)
        x = x + MLP(LayerNorm(x))
    }
    noise = Linear(LayerNorm(x), out=A)
}

# --- from noise to a plan ---

layer Denoise(noisy: [N, L, A], features: [N, T, V]; network: layer, steps: int, trained: int,
              fast: bool) -> (plan: [N, L, A]) {
    """
    Removes noise step by step. In training, `trained` steps with a squared cosine schedule added
    it. DDPM goes back through all of them and adds a little new noise each time; `fast` is DDIM,
    which adds none and can leave out steps.
    """
    let stride = trained ÷ steps
    let kept = for t in 0:trained + 1 {
        yield cos((1.0 * t / trained + 0.008) / 1.008 * 1.5707963267948966)^2
    }
    # share of the signal that is left; a single step removes at most 99.9% of it
    let logs = for t in 0:trained {
        yield log(max(kept[t + 1] / kept[t], 0.001))
    }
    let (at, clean_a, clean_b, from_clean, from_noisy, from_noise, sigma) = for i in 0:steps {
        let t = i * stride
        let now = exp(sum(logs[0:t + 1]))
        let next = ifelse(i > 0, exp(sum(logs[0:max(t - stride + 1, 0)])), 1.0)
        let one = now / next
        yield (1.0 * t, sqrt(1.0 / now), sqrt(1.0 / now - 1.0),
               sqrt(next) * ifelse(fast, 1.0, (1.0 - one) / (1.0 - now)),
               ifelse(fast, 0.0, sqrt(one) * (1.0 - next) / (1.0 - now)),
               ifelse(fast, sqrt(1.0 - next), 0.0),
               ifelse(fast, 0.0, sqrt((1.0 - next) / (1.0 - now) * (1.0 - one))))
    }
    x = noisy
    scan (t, a, b, c, d, e, s) in (const(at), const(clean_a), const(clean_b), const(from_clean),
                                   const(from_noisy), const(from_noise), const(sigma)),
        reverse=true {
        noise = network(x, Expand(t, [N]), features)
        clean = min(max(a .* x - b .* noise, -1.0), 1.0)
        x = c .* clean + d .* x + e .* noise + s .* random_normal_like(x)
    }
    plan = x
}

# --- models ---

model DiffusionPolicy(images: [N, T, 3, H, W], position: [N, T, P]; T: int = 2, H: int = 96,
                      W: int = 96, P: int = 2, actions: int = 2, horizon: int = 16,
                      execute: int = 8, crop: (int, int) = (84, 84), points: int = 32,
                      widths: (int...) = (512, 1024, 2048), step_dim: int = 128, steps: int = 100,
                      trained: int = 100, fast: bool = false)
    -> (next: [N, execute, actions], plan: [N, horizon, actions]) {
    """
    The policy with the convolutional network, for pushing a T-shaped block into place. From the
    last `T` images (-1..1) and positions of the robot it draws a plan of `horizon` actions, whose
    first step belongs to the oldest image. The robot carries out the `execute` actions from the
    present on and then plans again. All values are scaled to -1..1.
    """
    features = Observation(images, position; crop, points)
    plan = Denoise(random_normal_like(zeros([N, horizon, actions])), features;
                   network=UNet(; widths, step_dim), steps, trained, fast)
    next = plan[:, T - 1:T - 1 + execute]
}

model DiffusionPolicyTransformer(images: [N, T, 3, H, W], position: [N, T, P]; T: int = 2,
                                 H: int = 96, W: int = 96, P: int = 2, actions: int = 2,
                                 horizon: int = 16, execute: int = 8, crop: (int, int) = (84, 84),
                                 points: int = 32, dim: int = 256, layers: int = 8, heads: int = 4,
                                 steps: int = 100, trained: int = 100, fast: bool = false)
    -> (next: [N, execute, actions], plan: [N, horizon, actions]) {
    """The policy with the transformer, which follows quick changes of the actions better."""
    features = Observation(images, position; crop, points)
    plan = Denoise(random_normal_like(zeros([N, horizon, actions])), features;
                   network=NoiseTransformer(; dim, layers, heads), steps, trained, fast)
    next = plan[:, T - 1:T - 1 + execute]
}
```

- **Fidelity:** faithful to the released code with images: `DiffusionPolicy` has the convolutional,
  `DiffusionPolicyTransformer` the transformer network, each with the whole sampling. Left out: the
  policies without images, conditions written into the plan itself, random crops and the training.
- **Checked:** against a transcription of the official networks and the samplers of `diffusers`,
  with the weights that LeRobot trained for Push-T: plans agree within 3e-6 after 100 steps of DDPM
  and within 8e-7 after 8, 16 and 100 steps of DDIM. The transformer agrees within 6e-6 with random
  weights.
- **Order of the condition:** as in the official code the images come before the position. LeRobot
  has them the other way round; for the check, the columns of its weights were swapped.
- **Played:** through the export with 16 steps of DDIM, these weights solved 10 of 15 games of
  Push-T (seeds 100,000 to 100,014), with a mean best reward of 0.93. LeRobot reports 65.4% and
  0.955 over 500 games with 100 steps of DDPM.
- **Input:** everything is scaled to -1..1 with the range of the training data; LeRobot normalizes
  images with the values of ImageNet.
- **Parameters:** 262,709,026, of which 251,511,938 are in the U-Net and 11,197,088 in the image
  encoder. The transformer policy has 20,173,986. The paper lists 256M and 22M for all tasks, but
  Push-T has only one camera and so a single encoder.
- **Std ops:** `ReLU`, `GroupNorm`, `Conv`, `Softmax`, `Flatten`, `Reshape`, `Sum`, `arange`,
  `Stack`, `Rearrange`, `MaxPool`, `Linear`, `Concat`, `Mish`, `Split`, `Unsqueeze`,
  `TimestepEmbedding`, `ConvTranspose`, `MLP`, `Where`, `MultiHeadAttention`, `LayerNorm`, `cos`,
  `log`, `max`, `sqrt`, `const`, `Expand`, `min`, `random_normal_like`, `zeros`.
- **Local layers:** `ResidualBlock`, `SpatialSoftmax`, `Observation`, `ConvBlock`, `FilmBlock`,
  `UNet`, `NoiseTransformer`, `Denoise`.
- **ONNX:** exports with `sinnd-onnx`, 124 nodes for each model, the network is in the body of a
  loop. onnxruntime draws the random numbers in this loop only up to opset 21 (`--opset 21`).

## References

- **Paper:** Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ
  Tedrake, Shuran Song, "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion", RSS
  2023. <https://arxiv.org/abs/2303.04137>; extended in The International Journal of Robotics
  Research, 2024, <https://doi.org/10.1177/02783649241273668>
- **Code:** <https://github.com/real-stanford/diffusion_policy>
- **Reference implementation:** <https://github.com/huggingface/lerobot>, weights
  <https://huggingface.co/lerobot/diffusion_pusht>
- **Further reading:** Cheng Chi et al., "Universal Manipulation Interface: In-The-Wild Robot
  Teaching Without In-The-Wild Robots", 2024, <https://arxiv.org/abs/2402.10329>; Yanjie Ze et al.,
  "3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations", RSS
  2024, <https://arxiv.org/abs/2403.03954>
