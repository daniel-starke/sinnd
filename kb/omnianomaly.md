---
name: OmniAnomaly
authors: [Ya Su, Youjian Zhao, Chenhao Niu, Rong Liu, Wei Sun, et al.]
organization: [Tsinghua University, Stevens Institute of Technology, Beijing University of Posts and Telecommunications]
published: 2019-07-25
venue: KDD 2019
field: time-series
tags: [anomaly-detection, multivariate, unsupervised, vae, rnn, gru, normalizing-flow, planar-flow, reconstruction, interpretability]
parameters:
  OmniAnomaly (servers, 38 metrics): 2.61M
  OmniAnomaly (SMAP, 25 metrics): 2.58M
  OmniAnomaly (MSL, 55 metrics): 2.65M
compute:
  OmniAnomaly (38 metrics): 257 MMACs @ window of 100 steps
license: MIT
sinnd: faithful
---

# OmniAnomaly

OmniAnomaly watches a machine through dozens of metrics at once and reports the moments that do not
fit its normal behavior. It is a variational autoencoder with memory: recurrent networks compress
the last 100 minutes into three random numbers per minute and rebuild the metrics from them. What
cannot be rebuilt well is an anomaly.

## Purpose and applications

A server reports its load, memory, network traffic and more every minute. Faults are rare, of many
kinds and hardly ever labeled, so a detector has to learn from normal operation alone. One detector
per metric means many models and many false alarms, and it misses what the metrics say together.

Earlier methods had one of two gaps, according to the authors. Recurrent networks follow the course
over time but know no chance. Autoencoders with random hidden states know chance but look at each
moment alone.

The paper tests the model with 28 servers of an Internet company and with data of a NASA satellite
(SMAP) and of the Mars rover Curiosity (MSL). The server data were published with the paper (SMD)
and are a standard test for anomaly detection today. The model is a common baseline there.

## Key innovations

- **Random hidden states with memory**: the encoder also reads its last draw, so the hidden states
  of a window hang together. On the side of the decoder the paper joins them by a linear Gaussian
  state space model.
- **Planar normalizing flow**: 20 small invertible steps bend the bell curve of the hidden states
  into other shapes.
- **Probability as score**: the decoder gives a mean and a deviation for every metric. The score is
  the logarithm of the probability of the measured values, so a metric that always varies a lot
  raises no alarm.
- **Explanation**: the score is a sum over the metrics. Those with the lowest share explain the
  alarm.
- **Threshold from extreme value theory**: a curve fitted to the lowest scores of the training data
  (*peaks over threshold*) gives the limit for an alarm.

## Architecture

Reference variant: one server, 38 metrics, window of 100 minutes.

| Stage | Operation | Output shape |
|---|---|---|
| Input | each metric scaled to 0 to 1 | `[N, 100, 38]` |
| Encoder memory | GRU with 500 units, two linear layers | `[N, 100, 500]` |
| Hidden states | per minute: mean and deviation from the memory and the last draw; a random draw | `[N, 100, 3]` |
| Flow | 20 planar steps | `[N, 100, 3]` |
| Decoder memory | GRU with 500 units, two linear layers | `[N, 100, 500]` |
| Expected values | linear layers for mean and deviation | `[N, 38]` twice |
| Score | logarithm of the normal density of the newest minute, summed over the metrics | `[N]` |

**The released code is simpler than the paper.** These points follow from the code and that of its
libraries (TensorFlow 1.12, tfsnippet):

1. The layers behind the GRUs have no ReLU, and the encoder has none between the last draw and mean
   and deviation.
2. The state space model of the hidden states is built but left out of the loss.
3. The loop that draws the hidden states is marked as not trainable (`back_prop=False`). TensorFlow
   then passes no gradients through it, so the encoder keeps its random start. Only the flow and the
   decoder learn.

A random recurrent network is still a usable summary of the past, as in an
[echo state network](echo-state-network.md). This may be why the results hold up.

## Features

- **Input:** any number of metrics, fixed at the start; windows of 100 steps.
- **Output:** a score for the newest step, shares of the metrics, and the expected value of each
  metric with its deviation.
- **Random:** the score depends on a draw; `draws` averages the hidden states of several. The code
  uses one, and the same noise for all windows of a batch.
- **One model per machine** for the servers; for SMAP and MSL one model for all parts of the craft.
- **Checkpoints:** none. The server data are in the repository.

## Compute and data

- **Data:** SMD, 28 servers, 38 metrics, 708,405 minutes for training and as many for the test, 4.2%
  anomalies; SMAP, 25 metrics, 13.1% anomalies in the test; MSL, 55 metrics, 10.7%.
- **Training:** Adam with a rate of 0.001, 50 windows per batch, up to 20 epochs (10 in the code)
  with 30% of the data for validation. An epoch takes 87 minutes for all servers on a GTX 1080 Ti,
  48 for SMAP and 11 for MSL.
- **F1 with the automatic threshold:** SMD 0.886, SMAP 0.843, MSL 0.899; LSTM-VAE 0.784, 0.730 and
  0.678; LSTM-NDT 0.604, 0.891 and 0.564.
- **F1 with the best threshold:** 0.962, 0.854 and 0.901.
- **Explanation:** of the metrics that experts named for an anomaly, 80% are among as many metrics
  with the lowest shares (LSTM-VAE 50%).
- **These scores count generously:** if one minute of an anomaly is found, all its minutes count as
  found (*point adjustment*). Kim et al. show that random scores do very well under this rule, too.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Without parts | 2019 | LSTM or simple recurrence instead of the GRU, no link between hidden states, no flow; all a little worse | — |
| LSTM-VAE | 2018 | hidden states that do not know each other | — |
| Donut | 2018 | autoencoder for a single metric, by the same group | — |
| USAD | 2020 | two plain autoencoders trained against each other | — |
| Anomaly Transformer | 2021 | attention; anomalies are steps that hang on to their neighbors only | [Anomaly Transformer](anomaly-transformer.md) |

## Lineage

- **Predecessors:** the [variational autoencoder](vae.md); the [GRU](gru.md); LSTM-VAE and Donut for
  the probability of the rebuilt values as score; planar flows (Rezende and Mohamed); stochastic
  recurrent networks for speech for hidden states with memory.
- **Relatives:** [Deep State Space Models](deep-state-space.md), where the state space model does
  the main work; [Real NVP](real-nvp.md) for more powerful flows.
- **Successors:** [Anomaly Transformer](anomaly-transformer.md), USAD and others use its data and
  its way of scoring.

## Strengths and weaknesses

### Strengths

- Needs no labels, only a time of mostly normal operation.
- Looks at all metrics together and still names the ones to blame.
- Scores take the usual variation of each metric into account.
- The same settings work for servers and spacecraft.

### Weaknesses

- Paper and code are two different models, see above.
- Slow: two loops over 100 steps for every single minute, and one model per server.
- Its F1 depends on point adjustment. In our run random scores reach 0.97, 0.85 and 0.91 on three
  servers under the same rule.
- The threshold needs a setting that differs between the data sets.
- The code scales the test data by their own minimum and maximum, which are not known in real use.

## SiNND

```sinnd
import std.nn

layer Recurrence(x: [N, T, C]; hidden: int) -> (y: [N, T, hidden]) {
    """A GRU as in TensorFlow: the reset gate works on the state before the matrix product, unlike in the std op."""
    let gates = Linear(; out=2hidden)
    let candidate = Linear(; out=hidden)
    h = zeros([N, hidden])
    y = scan now in x, axis=1 {
        (reset, keep) = Split(sigmoid(gates(Concat(now, h, axis=1))), (hidden, hidden), axis=1)
        h = keep .* h + (1.0 - keep) .* tanh(candidate(Concat(now, reset .* h, axis=1)))
        yield h
    }
}

layer Memory(x: [N, T, C]; hidden: int) -> (y: [N, T, hidden]) {
    """What was seen so far: a GRU and two linear layers. The paper has a ReLU behind them, the code has none."""
    y = Linear(Linear(Recurrence(x; hidden); out=hidden); out=hidden)
}

layer Deviation(x: [S..., C]; out: int, least: float = 1e-4) -> (y: [S..., out]) {
    """A standard deviation from a linear layer, never below `least`."""
    y = Softplus(Linear(x; out)) + least
}

layer TruncatedNormal(; draws: int, steps: int, size: int, tries: int = 8) -> (y: [draws, steps, size]) {
    """Normal numbers without those beyond 2: the first one of a few tries that lies within."""
    z = random_normal([tries, draws, steps, size])
    first = ArgMax(Where(abs(z) .< 2.0, 1.0, 0.0); axis=0)
    y = GatherElements(z, Unsqueeze(first, axis=0); axis=0)[0]
}

layer PlanarFlow(z: [S..., D]) -> (y: [S..., D]) {
    """Shifts all points along one direction, by an amount that changes across a plane; `u` is bent so that it can be undone."""
    param w: [D]
    param b: []
    param u: [D]
    along = Sum(w .* u)
    direction = u + (Softplus(along) - 1.0 - along) ./ Sum(w .* w) .* w
    y = z + tanh(Sum(z .* w, axes=-1, keepdims=true) .+ b) .* direction
}

model OmniAnomaly(x: [N, window, metrics];
                  window: int = 100, metrics: int = 38, size: int = 3, hidden: int = 500, flows: int = 20, draws: int = 1)
    -> (score: [N], per_metric: [N, metrics], mean: [N, metrics], deviation: [N, metrics]) {
    """
    Judges the newest minute of a machine by the last 100 minutes of its metrics, each scaled to 0 to 1. `score` is the
    logarithm of the probability of the values; low scores are anomalies, and the metrics with the lowest `per_metric`
    explain them. `mean` and `deviation` say what the model would have expected.
    """
    seen = Memory(x; hidden)
    noise = TruncatedNormal(; draws, steps=window, size)()
    z = zeros([draws, N, size])
    path = scan (h, e) in (Rearrange(seen, [N, window, hidden], [window, N, hidden]),
                           Rearrange(noise, [draws, window, size], [window, draws, size])) {
        both = Concat(Expand(Unsqueeze(h, axis=0), [draws, N, hidden]), z, axis=2)
        z = Linear(both; out=size) + Deviation(both; out=size) .* Unsqueeze(e, axis=1)
        yield z
    }
    for _ in 0:flows {
        path = PlanarFlow(path)
    }
    hidden_state = Rearrange(Mean(path, axes=1), [window, N, size], [N, window, size])
    d = Memory(hidden_state; hidden)[:, -1]
    mean = Linear(d; out=metrics)
    deviation = Deviation(d; out=metrics)
    per_metric = -0.5 * ((x[:, -1] - mean) ./ deviation).^2 - log(deviation) - 0.5 * log(2.0 * 3.141592653589793)
    score = Sum(per_metric, axes=1)
}
```

- **Fidelity:** faithful to the authors' code for detection. We trained a transcription as the code
  does it on three of the 28 servers (1-1, 2-1 and 3-7), one start and 2,000 steps each. F1 with the
  best threshold: 0.999, 0.935 and 1.000 (paper: 0.962 over all servers); without point adjustment
  only 0.36, 0.20 and 0.19. With a trained encoder and the prior in the loss it was no better:
  0.997, 0.926 and 0.976.
- **Export against transcription:** score, shares, means and deviations within a relative 2e-6 for
  random weights, with one and three draws and two sizes. With the trained weights the scores of 48
  windows per server differ by at most 5.3e-5.
- **Noise:** the code draws from a normal distribution without the values beyond 2. ONNX has no such
  op; the block takes the first of eight draws that lies within.
- **GRU:** the reset gate acts before the matrix product as in TensorFlow; the std op follows
  PyTorch.
- **Left out:** the loss with the state space model, the search for the threshold and the scaling of
  the metrics.
- **Std ops:** `Linear`, `zeros`, `Split`, `sigmoid`, `Concat`, `tanh`, `Softplus`, `random_normal`,
  `ArgMax`, `Where`, `abs`, `GatherElements`, `Unsqueeze`, `Sum`, `Rearrange`, `Expand`, `Mean`,
  `log`.
- **Local layers:** `Recurrence`, `Memory`, `Deviation`, `TruncatedNormal` and `PlanarFlow`.
- **ONNX:** exports with `sinnd-onnx`: 381 nodes with three `Scan` loops and 2,607,740 parameters.
  onnxruntime runs the random numbers only up to opset 21.

## References

- **Paper:** Ya Su, Youjian Zhao, Chenhao Niu, Rong Liu, Wei Sun, Dan Pei, "Robust Anomaly Detection
  for Multivariate Time Series through Stochastic Recurrent Neural Network", KDD 2019,
  <https://doi.org/10.1145/3292500.3330672>, open copy
  <https://netman.aiops.org/wp-content/uploads/2019/08/OmniAnomaly_camera-ready.pdf>
- **Code and server data:** <https://github.com/NetManAIOps/OmniAnomaly>
- **Reference implementation:** the library of the code for flows and variational inference,
  <https://github.com/haowen-xu/tfsnippet>
- **Planar flows:** Danilo Jimenez Rezende, Shakir Mohamed, "Variational Inference with Normalizing
  Flows", ICML 2015, <https://arxiv.org/abs/1505.05770>
- **On point adjustment:** Siwon Kim, Kukjin Choi, Hyun-Soo Choi, Byunghan Lee, Sungroh Yoon,
  "Towards a Rigorous Evaluation of Time-series Anomaly Detection", AAAI 2022,
  <https://arxiv.org/abs/2109.05257>
- **USAD:** Julien Audibert et al., "USAD: UnSupervised Anomaly Detection on Multivariate Time
  Series", KDD 2020, <https://doi.org/10.1145/3394486.3403392>
