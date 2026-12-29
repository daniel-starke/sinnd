---
name: FaceNet
aliases: [Inception-ResNet-v1 FaceNet, ArcFace]
authors: [Florian Schroff, Dmitry Kalenichenko, James Philbin]
organization: [Google]
published: 2015-03-12
venue: CVPR 2015
field: vision/classification
tags: [cnn, inception, residual, face-recognition, metric-learning, triplet-loss, embedding]
parameters:
  NN1 (Zeiler&Fergus): 140M
  NN2 (Inception): 7.5M
  Inception-ResNet-v1 (facenet-pytorch): 23.5M
compute:
  NN1: 1.6 GMACs @ 220²
  NN2: 1.6 GMACs @ 224²
  NN4: 285 MMACs @ 96²
  Inception-ResNet-v1: 1.42 GMACs @ 160²
license: MIT (davidsandberg/facenet, facenet-pytorch)
sinnd: faithful
---

# FaceNet

A deep network that maps a face image to a compact Euclidean embedding in which the squared
distance measures face similarity, trained directly with a triplet loss. With one 128-byte
embedding per face, verification, recognition and clustering become thresholding, nearest-neighbor
search and k-means; FaceNet set records on LFW and YouTube Faces and made embedding-based face
recognition the standard.

## Purpose and applications

Built to replace classifier bottlenecks and per-task pipelines in face recognition with one learned
metric that generalizes to identities never seen in training. Used for face verification
(same person or not), identification against a gallery, face clustering in photo collections, and
as the embedding stage after a face detector and aligner (MTCNN, RetinaFace); its open
re-implementations (Inception-ResNet-v1 by David Sandberg, ported to PyTorch as facenet-pytorch) are
widely used.

## Key innovations

- **End-to-end embedding learning**: the network output is L2-normalized to the unit hypersphere
  and trained so that distances, not class scores, carry identity; no intermediate bottleneck, PCA
  or joint Bayesian model.
- **Triplet loss**: for an anchor `a`, a positive `p` of the same identity and a negative `n`, the
  loss `max(‖f(a) − f(p)‖² − ‖f(a) − f(n)‖² + α, 0)` with margin `α = 0.2` pulls same identities
  together and pushes others apart by the margin.
- **Online semi-hard triplet mining**: negatives are chosen within large mini-batches (a few
  thousand faces, about 40 per identity) that are farther than the positive but inside the margin,
  avoiding collapse from the hardest negatives.
- **Harmonic embeddings**: embeddings of different networks made compatible with each other.

## Architecture

The paper trains two families: NN1, a 22-layer Zeiler&Fergus network with 1x1 convolutions (220x220
input, 140M parameters), and Inception networks NN2 (224x224, 7.5M), NN3 (160x160), NN4 (96x96)
and small NNS1/NNS2, all ending in a 128-d L2-normalized embedding. Google released no code or
weights; the reference variant here is Inception-ResNet-v1 of the open FaceNet re-implementation
(weights `20180402-114759`, VGGFace2) as ported by facenet-pytorch. An aligned 160x160 face,
standardized to `(x − 127.5) / 128`, passes an Inception-ResNet stem, 5 Inception-ResNet-A blocks
(residuals scaled by 0.17), reduction A, 10 Inception-ResNet-B blocks (0.10), reduction B, 5
Inception-ResNet-C blocks (0.20) and one without ReLU; global average pooling, a linear bottleneck
to 512 and batch normalization give the embedding, which is L2-normalized.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Aligned RGB face crop, values 0 to 255, standardized | `[N, 3, 160, 160]` |
| Stem | 6 conv-BN-ReLU (3x3 s2, 3x3, 3x3, 1x1, 3x3, 3x3 s2), max pool | `[N, 256, 17, 17]` |
| Inception-ResNet-A | 5 blocks, 3 branches, scale 0.17 | `[N, 256, 17, 17]` |
| Reduction A | Strided conv branches and max pool | `[N, 896, 8, 8]` |
| Inception-ResNet-B | 10 blocks, 1x7/7x1 branch, scale 0.10 | `[N, 896, 8, 8]` |
| Reduction B | Three strided conv branches and max pool | `[N, 1792, 3, 3]` |
| Inception-ResNet-C | 5 + 1 blocks, 1x3/3x1 branch, scale 0.20 | `[N, 1792, 3, 3]` |
| Embedding | Average pool, Linear 512 (no bias), BatchNorm, L2 normalization | `[N, 512]` |

## Features

- Input: a tightly cropped (paper) or MTCNN-aligned (re-implementations) face; the open models
  expect 160x160 RGB with fixed standardization.
- Output: a unit-length embedding (128-d in the paper, 512-d in the open models); two faces match
  when the squared distance is below a threshold (about 1.1 in the paper's illustration).
- Open weights: `20180402-114759` (VGGFace2) and `20180408-102900` (CASIA-WebFace), both with their
  classification heads (8,631 and 10,575 identities); facenet-pytorch adds a PyTorch MTCNN.

## Compute and data

- **Training data:** paper: 100M to 200M face thumbnails of about 8M identities (Google internal).
  Open model: VGGFace2, about 3.3M faces of about 9,000 identities, aligned with MTCNN.
- **Training cost:** paper: random initialization, SGD with AdaGrad, 1,000 to 2,000 hours on a CPU
  cluster. Open model: softmax classification loss instead of the triplet loss, which gave the
  best results there.
- **Results:** paper: LFW 99.63% (with face alignment), YouTube Faces DB 95.12%. Open
  Inception-ResNet-v1: LFW 99.65% (VGGFace2) and 99.05% (CASIA-WebFace).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| NN1 | 2015 | Zeiler&Fergus CNN with 1x1 convolutions, maxout fully connected layers, 220x220 input, 128-d output | — |
| NN2 / NN3 / NN4 | 2015 | GoogLeNet-style Inception networks at 224, 160 and 96 pixels with L2 pooling in some modules | — |
| NNS1 / NNS2 | 2015 | Small Inception networks for mobile (26M and 4.3M parameters, 220M and 20M multiply-adds) | — |
| Inception-ResNet-v1 (open FaceNet) | 2017 | The reference variant: 512-d, softmax training on CASIA-WebFace or VGGFace2 | — |
| SphereFace / CosFace | 2017-18 | Classification with a multiplicative angular or additive cosine margin on normalized features instead of triplets | — |
| ArcFace | 2018 | Classification head `s · cos(θ_y + m)` on normalized embedding and class weights (`s = 64`, `m = 0.5`), ResNet50/100 backbones on 112x112 faces aligned with five landmarks, 512-d embedding; the head is dropped after training | — |

## Lineage

- **Predecessors:** DeepFace and DeepID (classification bottleneck embeddings),
  [Siamese network](siamese-network.md) and contrastive loss, triplet ranking losses (LMNN),
  [Inception](inception.md) (GoogLeNet), Zeiler&Fergus network.
- **Successors:** SphereFace, CosFace, ArcFace (margin-based classification losses);
  metric learning with triplet and proxy losses in retrieval and re-identification.

## Strengths and weaknesses

### Strengths

- One compact embedding solves verification, identification and clustering; new identities need no
  retraining.
- Direct optimization of the distance that is used at test time; strong generalization with enough
  data.

### Weaknesses

- Triplet training needs huge data and careful mining; convergence is slow (thousands of CPU hours)
  and margin-based classification losses (ArcFace) later trained more easily and scored higher.
- Depends on face detection and alignment; accuracy differs across demographics and degrades with
  pose, occlusion and low resolution; privacy and surveillance concerns.

## SiNND

```sinnd
import std.nn

layer BasicConv(x: [N, C, H, W]; out: int, kernel: (int, int), stride: int = 1,
                pad: (int, int) = (0, 0))
    -> (y) {
    """Convolution without bias, batch normalization (eps 1e-3, as in TensorFlow) and ReLU."""
    y = ReLU(BatchNorm(Conv(x; out, kernel, stride, pad, use_bias=false), eps=1e-3))
}

layer Block35(x: [N, 256, H, W]; scale: float) -> (y: [N, 256, H, W]) {
    """Inception-ResNet-A (35x35 grid in the paper, 17x17 at 160x160): three branches."""
    b0 = BasicConv(x, out=32, kernel=(1, 1))
    b1 = BasicConv(BasicConv(x, out=32, kernel=(1, 1)), out=32, kernel=(3, 3), pad=(1, 1))
    b2 = BasicConv(x, out=32, kernel=(1, 1))
    b2 = BasicConv(BasicConv(b2, out=32, kernel=(3, 3), pad=(1, 1)), out=32, kernel=(3, 3),
                   pad=(1, 1))
    y = ReLU(Conv(Concat(b0, b1, b2, axis=1), out=256, kernel=1) * scale + x)
}

layer Block17(x: [N, 896, H, W]; scale: float) -> (y: [N, 896, H, W]) {
    """Inception-ResNet-B: 1x1 branch and factorized 1x7, 7x1 branch."""
    b0 = BasicConv(x, out=128, kernel=(1, 1))
    b1 = BasicConv(x, out=128, kernel=(1, 1))
    b1 = BasicConv(BasicConv(b1, out=128, kernel=(1, 7), pad=(0, 3)), out=128, kernel=(7, 1),
                   pad=(3, 0))
    y = ReLU(Conv(Concat(b0, b1, axis=1), out=896, kernel=1) * scale + x)
}

layer Block8(x: [N, 1792, H, W]; scale: float, relu: bool = true) -> (y: [N, 1792, H, W]) {
    """Inception-ResNet-C: 1x1 branch and factorized 1x3, 3x1 branch."""
    b0 = BasicConv(x, out=192, kernel=(1, 1))
    b1 = BasicConv(x, out=192, kernel=(1, 1))
    b1 = BasicConv(BasicConv(b1, out=192, kernel=(1, 3), pad=(0, 1)), out=192, kernel=(3, 1),
                   pad=(1, 0))
    y = Conv(Concat(b0, b1, axis=1), out=1792, kernel=1) * scale + x
    if relu {
        y = ReLU(y)
    }
}

layer ReductionA(x: [N, 256, H, W]) -> (y) {
    """Mixed_6a: strided 3x3, 1x1-3x3-3x3 with stride and max pooling, concatenated."""
    b0 = BasicConv(x, out=384, kernel=(3, 3), stride=2)
    b1 = BasicConv(BasicConv(x, out=192, kernel=(1, 1)), out=192, kernel=(3, 3), pad=(1, 1))
    b1 = BasicConv(b1, out=256, kernel=(3, 3), stride=2)
    y = Concat(b0, b1, MaxPool(x, kernel=3, stride=2), axis=1)                  # 896 channels
}

layer ReductionB(x: [N, 896, H, W]) -> (y) {
    """Mixed_7a: three strided convolution branches and max pooling, concatenated."""
    b0 = BasicConv(BasicConv(x, out=256, kernel=(1, 1)), out=384, kernel=(3, 3), stride=2)
    b1 = BasicConv(BasicConv(x, out=256, kernel=(1, 1)), out=256, kernel=(3, 3), stride=2)
    b2 = BasicConv(BasicConv(x, out=256, kernel=(1, 1)), out=256, kernel=(3, 3), pad=(1, 1))
    b2 = BasicConv(b2, out=256, kernel=(3, 3), stride=2)
    y = Concat(b0, b1, b2, MaxPool(x, kernel=3, stride=2), axis=1)              # 1792 channels
}

model FaceNet(face: [N, 3, 160, 160]; dim: int = 512) -> (embedding: [N, dim]) {
    """
    Inception-ResNet-v1 FaceNet of facenet-pytorch (weights 20180402-114759, VGGFace2): an
    aligned RGB face crop with values 0 to 255 to a unit-length 512-d embedding; faces match
    when the squared distance of their embeddings is below a threshold.
    """
    x = (face - 127.5) / 128                                    # fixed image standardization
    group "Stem" {
        x = BasicConv(x, out=32, kernel=(3, 3), stride=2)                       # [N, 32, 79, 79]
        x = BasicConv(x, out=32, kernel=(3, 3))
        x = BasicConv(x, out=64, kernel=(3, 3), pad=(1, 1))
        x = MaxPool(x, kernel=3, stride=2)                                      # [N, 64, 38, 38]
        x = BasicConv(x, out=80, kernel=(1, 1))
        x = BasicConv(x, out=192, kernel=(3, 3))
        x = BasicConv(x, out=256, kernel=(3, 3), stride=2)                      # [N, 256, 17, 17]
    }
    for i in 0:5 {
        x = Block35(x, scale=0.17)
    }
    x = ReductionA(x)                                                           # [N, 896, 8, 8]
    for i in 0:10 {
        x = Block17(x, scale=0.10)
    }
    x = ReductionB(x)                                                           # [N, 1792, 3, 3]
    for i in 0:5 {
        x = Block8(x, scale=0.20)
    }
    x = Block8(x, scale=1.0, relu=false)
    x = BatchNorm(Linear(Mean(x, axes=(2, 3)), out=dim, use_bias=false), eps=1e-3)
    embedding = L2Normalize(x)
}
```

- **Fidelity:** faithful: facenet-pytorch's `InceptionResnetV1` in embedding mode (`classify=False`)
  with the fixed image standardization of its MTCNN; 23,482,624 parameters without batch
  normalization statistics and without the unused 8,631-class head. The released `20180402-114759`
  VGGFace2 weights in the export match facenet-pytorch within 1e-7 on two aligned test faces and
  random input. Face detection and alignment (MTCNN) are left out; dropout before the bottleneck is
  inactive at inference. The paper's own networks are not released.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `MaxPool`, `Concat`, `Mean`, `Linear`,
  `L2Normalize`.
- **Local layers:** `BasicConv`, `Block35`, `Block17`, `Block8`, `ReductionA`, `ReductionB`.
- **ONNX:** exports with `sinnd-onnx`.

## References

- **Paper:** Florian Schroff, Dmitry Kalenichenko, James Philbin, "FaceNet: A unified embedding for
  face recognition and clustering", CVPR 2015, <https://arxiv.org/abs/1503.03832>
- **Code:** no official code; open TensorFlow re-implementation
  <https://github.com/davidsandberg/facenet>
- **Reference implementation:** facenet-pytorch `InceptionResnetV1`
  <https://github.com/timesler/facenet-pytorch>
- **Further reading:** Jiankang Deng, Jia Guo, Niannan Xue, Stefanos Zafeiriou, "ArcFace: Additive
  angular margin loss for deep face recognition", arXiv 2018 (extended TPAMI version),
  <https://arxiv.org/abs/1801.07698>
