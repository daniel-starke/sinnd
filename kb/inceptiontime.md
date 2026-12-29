---
name: InceptionTime
authors: [Hassan Ismail Fawaz, Benjamin Lucas, Germain Forestier, Charlotte Pelletier, Daniel F. Schmidt, et al.]
organization: [Université Haute-Alsace, Monash University, Université Bretagne Sud]
published: 2019-09-11
venue: Data Mining and Knowledge Discovery 2020
field: time-series
tags: [classification, univariate, multivariate, cnn, inception, residual, ensemble]
parameters:
  InceptionTime (five networks, one channel, 2 classes): 2.10M
  one network: 420K
  one network without bottleneck: 1.48M
compute:
  InceptionTime (five networks): 598 MMACs @ series of 286 steps
license: GPL-3.0
sinnd: faithful
---

# InceptionTime

InceptionTime assigns a time series to a class. Five equal convolutional networks vote, each with
filters of three lengths side by side, up to 40 steps long. It was the first neural network on par
with the best method of its time, HIVE-COTE, and trains in a small fraction of the time.

## Purpose and applications

Many tasks come down to giving a class to a whole series: which heartbeat is abnormal, which
movement was made, which crop grows in a field seen from a satellite. The most accurate method of
2019, HIVE-COTE, joins 37 classifiers. Its cost grows with the square of the number of series and
the fourth power of their length; 1,500 series of 46 steps took it more than 8 days.

The authors looked for a network that would do for time series what AlexNet did for images:
accurate, and able to use millions of examples. InceptionTime learns from 8 million series in 13
hours. It is the usual neural baseline for this task and part of libraries such as aeon and tsai.

## Key innovations

- **Long filters of several lengths**: 10, 20 and 40 steps, about ten times longer than usual for
  images. One dimension less makes them affordable.
- **Inception module for series**: a *bottleneck* mixes 128 channels into 32 before the long
  filters. Without it a network has 3.5 times as many weights.
- **Five networks instead of one**: networks for small data sets vary a lot with their random start.
  Averaging five of them helps clearly; more than five brings nothing.
- **Study of the receptive field**: longer filters help with long series as long as there are enough
  examples, else they learn by heart.

## Architecture

Reference variant: the ensemble for the data set *Coffee*, one channel, 286 steps, 2 classes.

| Stage | Operation | Output shape |
|---|---|---|
| Input | series with mean 0 and deviation 1 | `[N, 1, 286]` |
| Modules 1 to 3 | filters of 40, 20 and 10 steps, and a maximum over 3 steps with a linear layer, 32 channels each; batch normalization, ReLU | `[N, 128, 286]` |
| Shortcut | linear layer with batch normalization around the three modules, ReLU behind the sum | `[N, 128, 286]` |
| Modules 4 to 6 | the same, with a second shortcut | `[N, 128, 286]` |
| Output | mean over time, linear layer, softmax | `[N, 2]` |
| Vote | mean of the five networks | `[N, 2]` |

The bottleneck comes before the three long filters only. The branch with the maximum reads all
channels. The first module of a series with one channel has no bottleneck.

With six modules the last layer sees 235 steps.

## Features

- **Input:** one or more channels. A trained network accepts any length, but it was trained and
  tested with series of equal length.
- **Settings:** the same for all data sets: 6 modules, 32 filters, 64 series per batch, 1,500
  epochs.
- **Small and large data:** from 28 series (Coffee) to millions.
- **Checkpoints:** none in the repository; the results of every single run are there.

## Compute and data

- **Data:** the UCR archive, 85 sets in the paper and 128 in the repository, with the given split
  into training and test; satellite images over time for the study of large data, artificial series
  for the study of filter lengths.
- **Training:** Adam with a rate of 0.001 that is halved after 50 epochs without progress, down to
  0.0001. The weights with the lowest training loss are kept.
- **Accuracy**, mean over 85 sets by the released table: 85.0%; without bottleneck 84.8%, without
  shortcuts 84.7%, with short filters (7 steps at most) 83.8%. Over 128 sets: 84.4%, a single
  network 83.6%.
- **Against HIVE-COTE:** better on 40 sets, equal on 6, worse on 39.
- **Against five ResNets:** better on 54, equal on 8, worse on 23.
- **Time:** 1,500 series of 46 steps take an hour on one GPU (HIVE-COTE: 8 days).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Single network | 2019 | no ensemble (`networks=1` in the block) | — |
| Without bottleneck, without shortcuts | 2019 | hardly any difference in accuracy | — |
| H-InceptionTime | 2022 | some fixed, hand-made filters next to the learned ones | — |
| LITE | 2023 | convolutions split into depth and channels, 2.34% of the weights of one network | — |
| TimesNet | 2022 | Inception blocks on series written as images; for classes and other tasks | [TimesNet](timesnet.md) |

## Lineage

- **Predecessors:** [Inception](inception.md), the version with shortcuts (Inception-v4) in
  particular; [ResNet](resnet.md) and its form for time series, the best network before;
  [AlexNet](alexnet.md) as the example in the title.
- **Compared with:** HIVE-COTE and other classical methods, five ResNets.
- **Relatives:** [TCN](tcn.md) for convolutions with gaps, [TimesNet](timesnet.md).
- **Successors:** H-InceptionTime and LITE by the same circle.

## Strengths and weaknesses

### Strengths

- As accurate as the best classical method of its time, without hand-made features.
- The cost grows in step with the number and the length of the series.
- One setting for all data sets.
- Simple: convolutions, a maximum and a mean.

### Weaknesses

- Five networks and 1,500 epochs are much work for a set of 28 series: the authors report 39 minutes
  of training for *Coffee*.
- Tends to learn small sets by heart; on *Wine* and *Beef* it is clearly behind HIVE-COTE.
- Chooses its weights by the training loss.
- The mean over time loses where in the series something happened.
- The gain over a ResNet ensemble is significant but small.

## SiNND

```sinnd
import std.nn

layer InceptionModule(x: [N, C, T]; filters: int = 32, bottleneck: int = 32, lengths: (int...) = (40, 20, 10))
    -> (y: [N, (len(lengths) + 1) * filters, T]) {
    """
    Convolutions of several lengths side by side on a few mixed channels, and a maximum over 3 steps that is mixed after.
    A series with a single channel, or `bottleneck=0`, goes into the convolutions as it is.
    """
    h = x
    if bottleneck > 0 && C > 1 {
        h = Conv(x; out=bottleneck, kernel=1, use_bias=false)
    }
    parts = for length in lengths {
        yield Conv(h; out=filters, kernel=length, pad=:same, use_bias=false)
    }
    highest = Conv(MaxPool(x; kernel=3, stride=1, pad=:same); out=filters, kernel=1, use_bias=false)
    y = ReLU(BatchNorm(Concat(parts..., highest, axis=1); eps=1e-3, momentum=0.99))
}

layer InceptionNetwork(x: [N, C, T]; classes: int, depth: int = 6, filters: int = 32, bottleneck: int = 32,
                       lengths: (int...) = (40, 20, 10), residual: bool = true) -> (y: [N, classes]) {
    """Six modules, a shortcut around every three of them, the mean over time and one linear layer."""
    h = x
    start = x
    for i in 0:depth {
        h = InceptionModule(h; filters, bottleneck, lengths)
        if residual && i % 3 == 2 {
            let width = (len(lengths) + 1) * filters
            shortcut = Conv(start; out=width, kernel=1, use_bias=false)
            h = ReLU(BatchNorm(shortcut; eps=1e-3, momentum=0.99) + h)
            start = h
        }
    }
    y = Softmax(Linear(GlobalAvgPool(h); out=classes))
}

model InceptionTime(x: [N, channels, T];
                    channels: int = 1, classes: int = 2, networks: int = 5, depth: int = 6, filters: int = 32,
                    bottleneck: int = 32, lengths: (int...) = (40, 20, 10), residual: bool = true) -> (y: [N, classes]) {
    """
    Probabilities of the classes of a time series, as the mean of five networks that differ only in their random start.
    Each series has mean 0 and deviation 1. The networks work for any length `T`.
    """
    votes = for _ in 0:networks {
        yield InceptionNetwork(x; classes, depth, filters, bottleneck, lengths, residual)
    }
    y = Mean(Stack(votes..., axis=0), axes=0)
}
```

- **Fidelity:** faithful to the authors' Keras code. We trained a transcription with their settings
  on five sets. Accuracy of the ensemble, and in brackets the two values that the authors publish:
  Coffee 100% (100%, 100%), GunPoint 100% (100%, 100%), ECG200 92.0% (91.0%, 93.0%), ArrowHead 86.3%
  (82.9%, 84.6%), ItalyPowerDemand 96.4% (96.8%, 96.5%).
- **Export against transcription:** within 1.2e-7 for random weights, with one to five networks, one
  to three channels, two lengths, other filters and without bottleneck or shortcuts. Within 1.4e-6
  for the trained weights on the whole test data of the five sets.
- **Left out:** nothing that is used after training.
- **Std ops:** `Conv`, `MaxPool`, `ReLU`, `BatchNorm`, `Concat`, `Softmax`, `Linear`,
  `GlobalAvgPool`, `Mean`, `Stack`.
- **Local layers:** `InceptionModule` and `InceptionNetwork`.
- **ONNX:** exports with `sinnd-onnx`: 334 nodes and 2,102,250 parameters.

## References

- **Paper:** Hassan Ismail Fawaz, Benjamin Lucas, Germain Forestier, Charlotte Pelletier, Daniel F.
  Schmidt, Jonathan Weber, Geoffrey I. Webb, Lhassane Idoumghar, Pierre-Alain Muller, François
  Petitjean, "InceptionTime: Finding AlexNet for Time Series Classification", Data Mining and
  Knowledge Discovery 34, 2020, <https://arxiv.org/abs/1909.04939>
- **Code and results:** <https://github.com/hfawaz/InceptionTime>
- **Reference implementation:** aeon, <https://github.com/aeon-toolkit/aeon>
- **H-InceptionTime:** Ali Ismail-Fawaz, Maxime Devanne, Jonathan Weber, Germain Forestier, "Deep
  Learning For Time Series Classification Using New Hand-Crafted Convolution Filters", IEEE Big Data
  2022, <https://doi.org/10.1109/BigData55660.2022.10020496>
- **LITE:** Ali Ismail-Fawaz, Maxime Devanne, Stefano Berretti, Jonathan Weber, Germain Forestier,
  "LITE: Light Inception with boosTing tEchniques for Time Series Classification", DSAA 2023,
  <https://doi.org/10.1109/DSAA60987.2023.10302569>
