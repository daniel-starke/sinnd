---
name: Siamese network
aliases: [Siamese neural network, Twin network, Siamese TDNN, Triplet network]
authors: [Jane Bromley, Isabelle Guyon, Yann LeCun, Eduard Säckinger, Roopak Shah]
organization: [AT&T Bell Laboratories]
published: 1993-11
venue: NIPS 1993
field: fundamental
fields: [vision/classification, language/embedding, vision/self-supervised]
tags: [siamese, metric-learning, weight-sharing, verification, one-shot, cnn]
parameters:
  Koch et al. Omniglot: 38.95M
sinnd: faithful
---

# Siamese network

Two copies of the same network, with shared weights, map two inputs to feature vectors, and a
distance between the vectors decides whether the inputs match. Introduced for signature
verification (Bromley et al. 1993), it is the basis of metric learning: face verification, one-shot
classification, sentence embeddings, dual-encoder retrieval and many self-supervised methods.

## Purpose and applications

Built for verification with classes unseen in training: a signature is accepted if its features
are close to those stored for the signer, so new signers need no retraining. The same scheme
verifies faces (DeepFace, [FaceNet](facenet.md)), recognizes new classes from one example
(one-shot learning on Omniglot), tracks objects (SiamFC), finds duplicate questions and
sentence pairs ([Sentence-BERT](sentence-bert.md)), and retrieves items with two towers
([two-tower retrieval](two-tower.md)). Self-supervised methods (SimCLR, BYOL, SimSiam,
[DINO](dino.md)) train siamese encoders on two augmented views of one image.

## Key innovations

- **Shared-weight twin subnetworks**: both inputs go through the same feature extractor, so the
  learned mapping is consistent and the distance is symmetric; only one leg is needed at test time
  to compute and store the features of a reference.
- **Learning a distance instead of classes**: the network is trained on pairs (same or different)
  to bring matching inputs close and push others apart, which generalizes to classes never seen in
  training.

## Architecture

Bromley et al. used a time delay neural network on signatures resampled to 200 points with 8
features each: a first convolutional layer of 12 × 64 units (receptive fields 8 × 11), a second
of 16 × 19 units (receptive fields 12 × 10), joined by the cosine of the angle between the two
feature vectors. Reference variant: the one-shot Omniglot network of Koch, Zemel and Salakhutdinov
(2015), whose twins are convolutional networks and whose head is a weighted L1 distance followed by
a logistic unit.

| Stage | Operation | Output shape |
|---|---|---|
| Input | two 105 × 105 grayscale characters | `[N, 1, 105, 105]` each |
| Conv 1 | 64 × 10×10, ReLU, max-pool 2 | `[N, 64, 48, 48]` |
| Conv 2 | 128 × 7×7, ReLU, max-pool 2 | `[N, 128, 21, 21]` |
| Conv 3 | 128 × 4×4, ReLU, max-pool 2 | `[N, 128, 9, 9]` |
| Conv 4 | 256 × 4×4, ReLU | `[N, 256, 6, 6]` |
| Features | fully connected, logistic | `[N, 4096]` per leg |
| Distance | `|h(a) - h(b)|` | `[N, 4096]` |
| Output | weighted sum, logistic | `[N, 1]` |

## Features

- Pairs (or triplets) of inputs of one modality; dual encoders with different towers extend it to
  two modalities ([CLIP](clip.md)).
- New classes need one or a few reference examples and no retraining; references can be encoded
  once and stored.
- The embedding supports nearest-neighbor search, clustering and thresholded verification.

## Compute and data

- **Training data:** Bromley et al.: pen trajectories of signatures from a digitizing tablet, in
  pairs of genuine signatures and of genuine and forged ones. Koch et al.: Omniglot, 1,623
  handwritten characters from 50 alphabets, 20 drawings each, with affine distortions of the
  training pairs.
- **Training cost:** Koch et al.: up to 200 epochs of SGD with momentum on up to 150,000 pairs.
- **Results:** Koch et al.: 92.0% accuracy on 20-way one-shot classification of Omniglot
  characters from alphabets unseen in training.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Siamese TDNN | 1993 | Time-delay convolutions over pen trajectories, cosine distance (the original) | — |
| Contrastive loss | 2005 | Pairs pulled together or pushed beyond a margin (Chopra, Hadsell, LeCun; DrLIM 2006) | — |
| Siamese CNN for one-shot learning | 2015 | Weighted L1 distance and logistic output (the reference variant) | — |
| Triplet network | 2015 | Anchor, positive and negative through one network, triplet loss | [FaceNet](facenet.md) |
| Fully convolutional siamese tracker (SiamFC) | 2016 | Cross-correlation of exemplar and search features | — |
| Siamese sentence encoders | 2019 | Pooled BERT features compared by cosine | [Sentence-BERT](sentence-bert.md) |
| Siamese self-supervised learning | 2020 | Two augmented views, contrastive (SimCLR) or with a predictor and stop-gradient (BYOL, SimSiam) | [DINO](dino.md) |
| Two-tower model | 2016 | Separate towers for queries and items, dot-product score | [Two-tower](two-tower.md) |

## Lineage

- **Predecessors:** time delay neural networks (Waibel et al. 1989), [LeNet](lenet.md)
  weight-shared convolutions.
- **Successors:** [FaceNet](facenet.md), [Sentence-BERT](sentence-bert.md),
  [ColBERT](colbert.md), [CLIP](clip.md) dual encoders, [DINO](dino.md),
  [JEPA](jepa.md), [two-tower retrieval](two-tower.md).

## Strengths and weaknesses

### Strengths

- Handles open sets of classes: verification and one-shot recognition without retraining.
- Shared weights halve the parameters and make the distance symmetric.
- Embeddings can be precomputed and indexed for fast search.

### Weaknesses

- Training depends on pair or triplet mining; random pairs are mostly easy and teach little.
- Decides by similarity only; a classifier trained on fixed classes is often more accurate when
  the classes are known in advance.
- Some self-supervised forms collapse to a constant embedding without negatives, stop-gradient
  or other tricks.

## SiNND

```sinnd
import std.nn

layer Twin(x: [N, 1, 105, 105]) -> (h: [N, 4096]) {
    """One leg of the network: four convolutions, then a logistic feature layer."""
    x = MaxPool(ReLU(Conv(x, out=64, kernel=10)), kernel=2)    # [N, 64, 48, 48]
    x = MaxPool(ReLU(Conv(x, out=128, kernel=7)), kernel=2)    # [N, 128, 21, 21]
    x = MaxPool(ReLU(Conv(x, out=128, kernel=4)), kernel=2)    # [N, 128, 9, 9]
    x = ReLU(Conv(x, out=256, kernel=4))                         # [N, 256, 6, 6]
    h = Sigmoid(Linear(Flatten(x), out=4096))
}

model SiameseNetwork(a: [N, 1, 105, 105], b: [N, 1, 105, 105]) -> (p: [N, 1]) {
    """One-shot Omniglot verifier of Koch et al. (2015): same twin, weighted L1 distance."""
    let twin = Twin(;)
    distance = abs(twin(a) - twin(b))      # both legs share the weights
    p = Sigmoid(Linear(distance, out=1))   # probability that a and b show the same class
}
```

- **Fidelity:** faithful: the convolutional siamese network of Koch et al.; 38,951,745 parameters.
  The `let`-bound `twin` gives both legs one set of weights (spec §9.2). Training (cross-entropy
  on pairs, L2 regularization, affine distortions) is left out.
- **Std ops:** `Conv`, `MaxPool`, `ReLU`, `Flatten`, `Linear`, `Sigmoid`, `abs`.
- **Local layers:** `Twin`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime); both legs read the
  same initializers.

## References

- **Paper:** Jane Bromley, Isabelle Guyon, Yann LeCun, Eduard Säckinger, Roopak Shah, "Signature
  verification using a "Siamese" time delay neural network", NIPS 6, 737-744, 1993.
  <https://proceedings.neurips.cc/paper/1993/hash/288cc0ff022877bd3df94bc9360b9c5d-Abstract.html>
- **Code:** none published with the paper; Koch et al. published none either.
- **Reference implementation:** PyTorch siamese network example
  <https://github.com/pytorch/examples/tree/main/siamese_network>
- **Further reading:** Koch, Zemel, Salakhutdinov, "Siamese neural networks for one-shot image
  recognition", ICML Deep Learning Workshop 2015,
  <https://www.cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf>; Chopra, Hadsell, LeCun, "Learning a
  similarity metric discriminatively, with application to face verification", CVPR 2005,
  <https://doi.org/10.1109/CVPR.2005.202>; Hoffer and Ailon, "Deep metric learning using triplet
  network", 2014, <https://arxiv.org/abs/1412.6622>; Chen and He, "Exploring simple siamese
  representation learning", CVPR 2021, <https://arxiv.org/abs/2011.10566>
