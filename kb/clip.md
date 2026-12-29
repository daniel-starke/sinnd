---
name: CLIP
aliases: [Contrastive Language-Image Pre-training]
authors: [Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, et al.]
organization: [OpenAI]
published: 2021-02-26
venue: ICML 2021
field: multimodal
fields: [vision/self-supervised, vision/classification]
tags: [contrastive-learning, dual-encoder, zero-shot, image-text, transformer, vision-transformer, cnn, attention-pooling, learned-temperature]
parameters:
  RN50: 102M
  RN101: 120M
  RN50x4: 178M
  RN50x16: 291M
  RN50x64: 623M
  ViT-B/32: 151M
  ViT-B/16: 150M
  ViT-L/14: 428M
  ViT-L/14@336px: 428M
license: MIT
sinnd: faithful
---

# CLIP

CLIP trains an image encoder and a text encoder together to tell which of 32,768 texts belongs to
which image. A classifier for any set of classes can then be written as a list of sentences: without
training on ImageNet, the largest model reaches 76.2% top-1 accuracy there, as much as the original
ResNet-50 with its 1.28 million labels.

## Purpose and applications

Image classifiers learn a fixed list of classes, and every new task needs new labels. CLIP takes its
supervision from texts that accompany images on the internet. The text encoder turns the names or
descriptions of classes into the weights of a linear classifier, which is applied to the output of
the image encoder.

It is used for classification without training examples, search in images by text and the reverse,
and to filter image-text data. Its encoders are parts of many other models: the text encoder in
image generators such as [Latent Diffusion](latent-diffusion.md), the image encoder in models that
talk about images such as [LLaVA](llava.md), both in detectors with an open vocabulary such as
[OWL-ViT](owl-vit.md).

## Key innovations

- **Supervision by natural language at scale** (§2.1, §2.2): 400 million pairs of images and texts,
  collected with 500,000 search terms, replace class labels.
- **Choosing instead of describing** (§2.3): to predict which text belongs to an image learns the
  classes of ImageNet 4 times more efficiently than to predict the bag of words of the text, which
  again is 3 times more efficient than a Transformer that writes the text (Figure 2).
- **Symmetric loss with a learned temperature** (§2.3): a cross-entropy over the texts for every
  image and over the images for every text of a batch. The scale of the scores is a parameter, and
  only a linear layer leads from each encoder into the common space.
- **Classifiers from sentences** (§3.1): "A photo of a {label}." instead of the label alone gives
  1.3 points more on ImageNet, the mean over 80 such sentences another 3.5 points. The class vectors
  are computed once.

## Architecture

Reference variant: ViT-B/32. `N` images are compared with `M` texts of `L` tokens (77 with the
padding).

| Stage | Operation | Output shape |
|---|---|---|
| Image | 224x224 pixels, normalized | `[N, 3, 224, 224]` |
| Patches | convolution 32x32 without bias, class token, learned positions, layer normalization | `[N, 50, 768]` |
| Image encoder | 12 Transformer blocks with 12 heads | `[N, 50, 768]` |
| Image vector | class token, layer normalization, linear layer without bias | `[N, 512]` |
| Text | byte-pair tokens between a start and an end token | `[M, L]` |
| Text encoder | table of 49,408 tokens, learned positions, 12 causal blocks of width 512 with 8 heads | `[M, L, 512]` |
| Text vector | state at the end token, layer normalization, linear layer without bias | `[M, 512]` |
| Scores | cosine of both vectors times the learned scale | `[N, M]` |

The blocks normalize before the attention and before the feed-forward network, whose activation is
the quick GELU `x sigmoid(1.702 x)`. The image encoder differs from [ViT](vision-transformer.md)
only in a further normalization before the first block. The text encoder is causal so that a
language model could start it or be trained with it (§2.4).

The **ResNet** encoders follow ResNet-D: three convolutions at the input, average pooling wherever
the size is halved. The global average pooling is replaced by one attention layer in which the mean
of the map asks and all places answer. The larger ones grow in width, depth and resolution together,
and only the width of the text encoder grows with them.

At the end of the training, the scale of the ViT-B/32 is 100, the upper limit that the paper sets
against instability.

## Features

- **Input:** images of 224x224 pixels (288, 384 and 448 for RN50x4, x16 and x64, 336 for the largest
  ViT) and texts of up to 77 tokens with start and end.
- **Output:** a vector per image and per text in the same space, 512 to 1,024 numbers.
- **Free choice of classes** without training; also a good feature extractor for linear classifiers.
- **Weights:** all nine models are released with the code.

## Compute and data

- **Training data:** WIT, 400 million pairs from the internet with at most 20,000 per search term.
  The texts have about as many words as the training data of GPT-2. It is not public.
- **Training:** 32 epochs with batches of 32,768 pairs, Adam with a weight decay of 0.2 and a cosine
  schedule, random square crops as the only augmentation. RN50x64 took 18 days on 592 V100 GPUs,
  ViT-L/14 12 days on 256; one more epoch at 336 pixels gives ViT-L/14@336px (§2.5).
- **Zero-shot (ViT-L/14@336px):** ImageNet 76.2% top-1 and 95% top-5. On 16 of 27 datasets CLIP
  beats a linear classifier on the features of a ResNet-50 (Figure 5).
- **Shifted data (Figure 13):** a ResNet-101 with the same accuracy on ImageNet falls to 37.7% on
  ImageNet-R, 32.6% on ObjectNet, 25.2% on ImageNet Sketch and 2.7% on ImageNet-A, CLIP keeps 88.9%,
  72.3%, 60.2% and 77.1%.
- **Linear classifier on its features:** 85.4% on ImageNet.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ALIGN | 2021 | 1.8 billion pairs with little filtering, EfficientNet-L2 and BERT-Large; 76.4% zero-shot on ImageNet | — |
| CLAP | 2022 | sounds instead of images | [CLAP](clap.md) |
| CoCa | 2022 | also writes captions: the first half of the text decoder gives the text vector; 86.3% zero-shot with 2.1B parameters | — |
| SigLIP | 2023 | decides for every pair on its own whether it matches (sigmoid), no softmax over the batch; 83.2% zero-shot with a 400M image encoder | — |
| ImageBind | 2023 | six modalities in one space, bound by images | [ImageBind](imagebind.md) |
| SigLIP 2 | 2025 | SigLIP with a captioning decoder, self-distillation and hidden patches in the training, many languages; 84.1% with the 400M encoder | — |

## Lineage

- **Predecessors:** VirTex, ICMLM and ConVIRT (images learned from texts, §1),
  [Vision Transformer](vision-transformer.md), [ResNet](resnet.md) and [Transformer](transformer.md)
  (the encoders), [Siamese networks](siamese-network.md) (two inputs in one space).
- **Successors:** [CLAP](clap.md), [ImageBind](imagebind.md), SigLIP; [OWL-ViT](owl-vit.md) and
  [YOLO-World](yolo-world.md) (detection); [LLaVA](llava.md) and [Flamingo](flamingo.md) (language
  models that see). [DALL·E](dall-e.md) sorts its images with CLIP,
  [Latent Diffusion](latent-diffusion.md), [MM-DiT](mmdit.md) and [FLUX](flux.md) read the text with
  it.

## Strengths and weaknesses

### Strengths

- Classifies without a single labeled example, as well as the original ResNet-50 on ImageNet.
- Loses much less accuracy on sketches, renditions and unusual views than models trained on
  ImageNet.
- Image and text vectors are computed separately and once, so search in large collections is cheap.
- Open weights in nine sizes.

### Weaknesses

- On average only as good as a linear classifier on ResNet-50 features where training data exist.
  The authors estimate that 1,000 times more compute would be needed to reach the state of the art
  this way (§6).
- Weak at fine distinctions (types of cars, aircraft, flowers), counting and tasks that are rare on
  the internet.
- The result depends on the wording of the sentences.
- Learns the social biases of its unfiltered training data (§7).
- Can only choose among given texts, not describe an image.

## SiNND

```sinnd
import std.nn

layer TransformerBlock(x: [N, T, D]; heads: int, causal: bool = false) -> (y: [N, T, D]) {
    """Attention and a feed-forward network with quick GELU, both with layer normalization before."""
    x = x + MultiHeadAttention(LayerNorm(x); heads, causal)
    y = x + Linear(QuickGELU(Linear(LayerNorm(x), out=4D)), out=D)
}

layer VisionTransformer(img: [N, 3, H, W]; embed: int, patch: int, width: int, layers: int,
                        heads: int) -> (y: [N, embed]) {
    """ViT with an additional normalization before the first block; the class token is the image."""
    param class_token: [1, width]
    param positions: [(H / patch) * (W / patch) + 1, width]
    x = Conv(img, out=width, kernel=patch, stride=patch, use_bias=false)
    x = Rearrange(x, [N, width, h, w], [N, (h, w), width])
    x = LayerNorm(Concat(Expand(class_token, [N, 1, width]), x, axis=1) .+ positions)
    for i in 0:layers {
        x = TransformerBlock(x; heads)
    }
    y = Linear(LayerNorm(x[:, 0]), out=embed, use_bias=false)
}

layer Bottleneck(x: [N, C, H, W]; width: int, stride: int) -> (y: [N, 4 * width, H / stride, W / stride]) {
    """Residual block in which average pooling, not a strided convolution, halves the size."""
    h = ReLU(BatchNorm(Conv(x, out=width, kernel=1, use_bias=false)))
    h = ReLU(BatchNorm(Conv(h, out=width, kernel=3, pad=:same, use_bias=false)))
    skip = x
    if stride > 1 {
        h = AvgPool(h, kernel=stride)
        skip = AvgPool(x, kernel=stride)
    }
    h = BatchNorm(Conv(h, out=4 * width, kernel=1, use_bias=false))
    if stride > 1 || C != 4 * width {
        skip = BatchNorm(Conv(skip, out=4 * width, kernel=1, use_bias=false))
    }
    y = ReLU(h + skip)
}

layer AttentionPool(x: [N, C, H, W]; out: int, heads: int) -> (y: [N, out]) {
    """The mean of the feature map attends once to itself and to every place of the map."""
    param positions: [H * W + 1, C]
    x = Rearrange(x, [N, C, H, W], [N, (H, W), C])
    x = Concat(Mean(x, axes=(1,), keepdims=true), x, axis=1) .+ positions
    h = ScaledDotProductAttention(Linear(x[:, 0:1], out=C), Linear(x, out=C), Linear(x, out=C); heads)
    y = Linear(h[:, 0]; out)
}

layer ModifiedResNet(img: [N, 3, H, W]; embed: int, width: int, depths: (int...), heads: int)
    -> (y: [N, embed]) {
    """ResNet-D with three convolutions as the stem, average pooling and attention pooling."""
    x = ReLU(BatchNorm(Conv(img, out=width / 2, kernel=3, stride=2, pad=1, use_bias=false)))
    x = ReLU(BatchNorm(Conv(x, out=width / 2, kernel=3, pad=:same, use_bias=false)))
    x = AvgPool(ReLU(BatchNorm(Conv(x, out=width, kernel=3, pad=:same, use_bias=false))), kernel=2)
    for (stage, depth) in enumerate(depths) {
        for block in 0:depth {
            x = Bottleneck(x, width=width * 2^stage, stride=ifelse(stage > 0 && block == 0, 2, 1))
        }
    }
    y = AttentionPool(x, out=embed; heads)
}

layer TextTransformer(@dtype(:int64) tokens: [M, L]; embed: int, vocab: int, context: int,
                      width: int, layers: int, heads: int) -> (y: [M, embed]) {
    """
    Causal Transformer. The state at the end-of-text token, which has the largest number of all
    tokens, stands for the text.
    """
    param positions: [context, width]
    x = Embedding(tokens; num=vocab, dim=width) .+ positions[0:L]
    for i in 0:layers {
        x = TransformerBlock(x; heads, causal=true)
    }
    x = Rearrange(LayerNorm(x), [M, L, D], [(M, L), D])
    y = Linear(Gather(x, arange(M) * L + ArgMax(tokens, axis=1)), out=embed, use_bias=false)
}

layer Compare(image: [N, D], text: [M, D]) -> (image: [N, D], text: [M, D], logits: [N, M]) {
    """Cosine of the angle between every image and every text, times a learned scale."""
    param log_scale: []
    image = L2Normalize(image)
    text = L2Normalize(text)
    logits = exp(log_scale) .* (image * text')
}

model CLIP(img: [N, 3, resolution, resolution], @dtype(:int64) tokens: [M, L]; resolution: int = 224, embed: int = 512, patch: int = 32,
           width: int = 768, layers: int = 12, heads: int = 12, vocab: int = 49408,
           context: int = 77, text_width: int = 512, text_layers: int = 12, text_heads: int = 8)
    -> (image: [N, embed], text: [M, embed], logits: [N, M]) {
    """
    CLIP ViT-B/32 for images of 224x224 pixels, normalized with the mean and the deviation of the
    training data. A softmax over the texts of a row of `logits` is the zero-shot classifier, one
    over both directions the training objective.
    """
    a = VisionTransformer(img; embed, patch, width, layers, heads)
    b = TextTransformer(tokens; embed, vocab, context, width=text_width, layers=text_layers,
                        heads=text_heads)
    (image, text, logits) = Compare(a, b)
}

model CLIPResNet(img: [N, 3, resolution, resolution], @dtype(:int64) tokens: [M, L]; resolution: int = 224, embed: int = 1024,
                 width: int = 64, depths: (int...) = (3, 4, 6, 3), vocab: int = 49408,
                 context: int = 77, text_width: int = 512, text_layers: int = 12,
                 text_heads: int = 8)
    -> (image: [N, embed], text: [M, embed], logits: [N, M]) {
    """CLIP RN50: the same text encoder with a modified ResNet-50 for the images."""
    a = ModifiedResNet(img; embed, width, depths, heads=width ÷ 2)
    b = TextTransformer(tokens; embed, vocab, context, width=text_width, layers=text_layers,
                        heads=text_heads)
    (image, text, logits) = Compare(a, b)
}
```

- **Fidelity:** faithful: `CLIP` is ViT-B/32 and `CLIPResNet` is RN50, both with the complete
  encoders and the comparison. The other sizes are hyper-parameters, e.g. ViT-L/14@336px with
  `resolution=336, embed=768, patch=14, width=1024, layers=24, heads=16, text_width=768, text_heads=12`.
  Left out: scaling, cropping and normalization of the images, the tokenizer and the loss.
- **Checked:** with the released weights against the `CLIPModel` of `transformers` (ViT-B/32) and
  against `resnet50_clip` of `timm` with the text model of `transformers` (RN50), for a photo and an
  image of noise with five texts. The vectors agree within 8e-7, the scores within 2.5e-5 (values up
  to 34.6). Both give the text "two cats sleeping on a pink couch next to remote controls" a
  probability of 0.998 for that photo.
- **Paper and code:** the paper names blur pooling for the ResNets, the code uses average pooling;
  the paper gives 49,152 tokens, the table has 49,408 rows. The block follows the code.
- **Parameters:** 151,277,313 (ViT-B/32) and 102,007,137 (RN50) as in the released files; the
  numbers of the other sizes above are counted with the same block.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `Linear`, `QuickGELU`, `Conv`, `Rearrange`,
  `Concat`, `Expand`, `ReLU`, `BatchNorm`, `AvgPool`, `Mean`, `ScaledDotProductAttention`,
  `Embedding`, `Gather`, `arange`, `ArgMax`, `L2Normalize`, `exp`.
- **Local layers:** `TransformerBlock`, `VisionTransformer`, `Bottleneck`, `AttentionPool`,
  `ModifiedResNet`, `TextTransformer` and `Compare`.
- **ONNX:** exports with `sinnd-onnx`, 537 nodes for ViT-B/32 and 485 for RN50.

## References

- **Paper:** Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini
  Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya
  Sutskever, "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021.
  <https://arxiv.org/abs/2103.00020>
- **Code:** <https://github.com/openai/CLIP>
- **Reference implementation:** `transformers` `CLIPModel` with the weights at
  <https://huggingface.co/openai/clip-vit-base-patch32>; RN50 at
  <https://huggingface.co/timm/resnet50_clip.openai>
- **Further reading:** Chao Jia et al., "Scaling Up Visual and Vision-Language Representation
  Learning With Noisy Text Supervision", ICML 2021, <https://arxiv.org/abs/2102.05918>; Jiahui Yu et
  al., "CoCa: Contrastive Captioners are Image-Text Foundation Models", 2022,
  <https://arxiv.org/abs/2205.01917>; Xiaohua Zhai et al., "Sigmoid Loss for Language Image
  Pre-Training", ICCV 2023, <https://arxiv.org/abs/2303.15343>; Michael Tschannen et al., "SigLIP 2:
  Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and
  Dense Features", 2025, <https://arxiv.org/abs/2502.14786>
