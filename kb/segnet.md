---
name: SegNet
aliases: [SegNet-Basic, Bayesian SegNet]
authors: [Vijay Badrinarayanan, Alex Kendall, Roberto Cipolla]
organization: [University of Cambridge]
published: 2015-11-02
venue: TPAMI 2017
field: vision/segmentation
tags: [cnn, encoder-decoder, max-unpooling, semantic-segmentation, batch-norm, road-scenes]
parameters:
  SegNet (VGG-16 encoder, CamVid 11 classes): 29.4M
license: CC BY-NC 4.0 (SegNet-Tutorial)
sinnd: faithful
---

# SegNet

SegNet is an encoder-decoder for semantic segmentation whose decoder upsamples with the max-pooling
indices of the matching encoder stage instead of learned deconvolutions or stored feature maps.
It segments road and indoor scenes with a fraction of the memory of FCN and DeconvNet and keeps
boundaries sharp.

## Purpose and applications

SegNet was designed for scene understanding on embedded platforms such as cars and robots, where
inference memory and time matter: road scenes (CamVid, KITTI-like driving) and indoor scenes (SUN
RGB-D). Its index-based unpooling is reused wherever an encoder-decoder must recover boundaries
cheaply, and Bayesian SegNet adds Monte Carlo dropout for uncertainty.

## Key innovations

- **Max-pooling indices for upsampling**: each encoder stores only the positions of the maxima of
  its 2x2 poolings (2 bits per window); the decoder places its values at these positions
  (max-unpooling) and fills the rest with zeros, so boundaries come back without learning to
  upsample and without keeping encoder feature maps.
- **Trainable decoder filters densify the sparse maps**: after each unpooling, convolutions with
  batch normalization turn the sparse map into dense features.
- **Encoder without fully connected layers**: only the 13 convolutional layers of VGG-16 (14.7M
  instead of 134M parameters), trained end to end with SGD.

## Architecture

The encoder is VGG-16 without its classifier: five stages of 3x3 convolutions (each with batch
normalization and ReLU) and 2x2 max pooling that rounds up and keeps the indices. The decoder
mirrors it: every stage unpools with the indices of its encoder stage to that stage's input size,
then applies convolutions with batch normalization and ReLU whose last one reduces the channels to
those of the next stage. A final 3x3 convolution gives the class scores and a softmax the
probabilities. For inference the SegNet tutorial folds the batch statistics into the batch
normalization scale and shift. Reference variant: `segnet_inference.prototxt` on CamVid (11
classes, 360x480).

| Stage | Operation | Output shape |
|---|---|---|
| Input | BGR image in [0, 255] | `[N, 3, 360, 480]` |
| Encoder 1 to 5 | 2-3 convolutions with BN and ReLU, 2x2 max pooling with indices | `[N, 64, 180, 240]` ... `[N, 512, 12, 15]` |
| Decoder 5 to 1 | max-unpooling with the indices, 1-3 convolutions with BN and ReLU | `[N, 512, 23, 30]` ... `[N, 64, 360, 480]` |
| Output | 3x3 convolution, softmax | `[N, 11, 360, 480]` |

## Features

- Inference memory of 1,052 MB and a 117 MB model for a 360x480 image, the smallest of the
  compared networks (FCN 1,806 MB and 539 MB, DeconvNet 1,872 MB and 877 MB).
- Any input size; pooling rounds up and the decoder unpools to the exact encoder sizes.
- Bayesian SegNet samples dropout at test time for per-pixel model uncertainty.
- Released Caffe models (CamVid, SUN RGB-D, PASCAL VOC, a driving web demo) in a modified Caffe.

## Compute and data

- **Training data:** CamVid (367 training and 233 test images of 360x480, 11 classes) and SUN
  RGB-D (5,285 training and 5,050 test images, 37 classes); median frequency class balancing,
  SGD at a fixed learning rate of 0.001 with momentum 0.9.
- **Training cost:** forward pass of 422.5 ms and backward pass of 488.7 ms for a 360x480 image in
  Caffe (paper Table 6).
- **Results:** CamVid test, SegNet trained on 3.5K images: 90.40 global accuracy, 71.20 class
  average accuracy, 60.10 mIoU (paper Table 2).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SegNet-Basic | 2015 | 4 encoders and 4 decoders of 7x7 convolutions with 64 channels and BN, no biases, no ReLU in the decoder | — |
| Bayesian SegNet | 2015 | dropout after the central encoders and decoders, sampled at test time | — |
| DeconvNet | 2015 | VGG-16 with fully connected layers, unpooling and learned deconvolutions | — |
| ENet | 2016 | small asymmetric encoder-decoder with unpooling for real-time use | — |

## Lineage

- **Predecessors:** [FCN](fcn.md), [VGG](vgg.md), DeconvNet (unpooling with switches), Ranzato et
  al. (unsupervised feature learning with pooling switches).
- **Successors:** Bayesian SegNet, ENet; [U-Net](u-net.md) and [DeepLab](deeplab.md) v3+
  dominate later encoder-decoders.

## Strengths and weaknesses

### Strengths

- Memory-efficient inference: only pooling indices pass from encoder to decoder.
- Sharp boundaries from unpooling at the positions of the maxima (BF score 46.84 on CamVid).
- Simple to train end to end; no learned upsampling, no CRF.

### Weaknesses

- Slower than FCN despite fewer parameters (422.5 ms against 317.1 ms forward in Table 6) because
  the decoder runs full-size convolutions.
- Lower accuracy than later dilated or pyramid models ([DeepLab](deeplab.md),
  [PSPNet](pspnet.md)); ADE20K mIoU 21.64 against 29.39 for FCN in the PSPNet paper.
- Unpooling copies a single position per window and needs the decoder to fill in the rest.

## SiNND

```sinnd
import std.nn

layer ConvBN(x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """
    3x3 convolution, batch normalization and ReLU. For inference SegNet folds the batch statistics
    into the BN scale and shift (`compute_bn_statistics.py`), so the BN is a per-channel affine.
    """
    param scale: [out]
    param shift: [out]
    y = Conv(x; out, kernel=3, pad=:same)
    y = ReLU(y .* Reshape(scale, [out, 1, 1]) .+ Reshape(shift, [out, 1, 1]))
}

layer Encoder(x: [N, C, H, W]; widths: (int...)) -> (y, where) {
    """
    Encoder stage of VGG-16: convolutions with BN and ReLU, then 2x2 max pooling (rounding up,
    as Caffe) that keeps the indices of the maxima.
    """
    for out in widths {
        x = ConvBN(x; out)
    }
    (y, where) = MaxPoolIndexed(x, kernel=(2, 2), ceil=true)
}

layer Decoder(x: [N, C, h, w], where: [N, C, h, w]; size: (int, int), widths: (int...)) -> (y) {
    """
    Decoder stage: upsampling with the pooling indices of the matching encoder stage to its size,
    then convolutions with BN and ReLU that densify the sparse map.
    """
    y = MaxUnpool(x, where; size)
    for out in widths {
        y = ConvBN(y; out)
    }
}

model SegNet(img: [N, 3, 360, 480]; classes: int = 11)
    -> (prob: [N, classes, 360, 480], labels: [N, 360, 480]) {
    """
    SegNet (`segnet_inference.prototxt` of the SegNet tutorial, CamVid): the 13 convolutions of
    VGG-16 as encoder, a mirrored decoder that upsamples with the max-pooling indices, and a 3x3
    convolution to the class scores. `img` is a BGR image in [0, 255] as OpenCV reads it.
    """
    (e1, i1) = Encoder(img, widths=(64, 64))                                 # [N, 64, 180, 240]
    (e2, i2) = Encoder(e1, widths=(128, 128))                                # [N, 128, 90, 120]
    (e3, i3) = Encoder(e2, widths=(256, 256, 256))                           # [N, 256, 45, 60]
    (e4, i4) = Encoder(e3, widths=(512, 512, 512))                           # [N, 512, 23, 30]
    (e5, i5) = Encoder(e4, widths=(512, 512, 512))                           # [N, 512, 12, 15]
    d5 = Decoder(e5, i5, size=(23, 30), widths=(512, 512, 512))
    d4 = Decoder(d5, i4, size=(45, 60), widths=(512, 512, 256))
    d3 = Decoder(d4, i3, size=(90, 120), widths=(256, 256, 128))
    d2 = Decoder(d3, i2, size=(180, 240), widths=(128, 64))
    d1 = Decoder(d2, i1, size=(360, 480), widths=(64,))
    prob = Softmax(Conv(d1, out=classes, kernel=3, pad=:same), axis=1)
    labels = ArgMax(prob, axis=1)
}
```

- **Fidelity:** faithful: `segnet_inference.prototxt` of the SegNet tutorial (CamVid, 11 classes,
  360x480): 29,449,355 parameters, as the 117 MB Caffe model on disk. Caffe pooling rounds up, so
  45x60 pools to 23x30 and the decoder unpools back to the sizes of the prototxt's `Upsample`
  layers. The inference BN is the per-channel scale and shift that `compute_bn_statistics.py`
  computes from the batch statistics. With scaled random weights (the released CamVid weights are
  no longer online), the ONNX export matches a PyTorch transcription (`max_pool2d` with indices,
  `max_unpool2d`) except where two candidates of a pooling window are equal within float rounding
  (relative gap below 1e-6), where the two runtimes may pick different positions. Left out:
  training (median frequency balanced softmax loss).
- **Std ops:** `Conv`, `ReLU`, `MaxPoolIndexed` (`ceil`), `MaxUnpool`, `Softmax`,
  `Reshape`, `ArgMax`.
- **Local layers:** `ConvBN` (convolution and folded BN, ReLU), `Encoder`, `Decoder`.
- **ONNX:** exports with `sinnd-onnx`; `MaxUnpool` exports as `ScatterND` into zeros
  (`--weights random` runs in onnxruntime).

## References

- **Paper:** Vijay Badrinarayanan, Alex Kendall, Roberto Cipolla, "SegNet: a deep convolutional
  encoder-decoder architecture for image segmentation", TPAMI 2017.
  <https://arxiv.org/abs/1511.00561>
- **Code:** <https://github.com/alexgkendall/SegNet-Tutorial> (`Models/segnet_inference.prototxt`,
  `Scripts/compute_bn_statistics.py`); Caffe fork <https://github.com/alexgkendall/caffe-segnet>
- **Reference implementation:** PyTorch `max_pool2d(return_indices=True)` and `max_unpool2d`
  <https://pytorch.org/docs/stable/generated/torch.nn.MaxUnpool2d.html>
- **Further reading:** Alex Kendall, Vijay Badrinarayanan, Roberto Cipolla, "Bayesian SegNet:
  model uncertainty in deep convolutional encoder-decoder architectures for scene understanding",
  2015, <https://arxiv.org/abs/1511.02680>; Adam Paszke et al., "ENet: a deep neural network
  architecture for real-time semantic segmentation", 2016, <https://arxiv.org/abs/1606.02147>
