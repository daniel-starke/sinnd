---
name: FNet

authors: [James Lee-Thorp, Joshua Ainslie, Ilya Eckstein, Santiago Ontañón]
organization: [Google Research]
published: 2021-05-09
venue: NAACL 2022
field: language
fields: [sequence]
tags: [transformer, encoder, attention-free, fourier, token-mixing, efficient-attention, long-context, language-model, masked-language-model, bert]
parameters:
  FNet-Base: 83M
  FNet-Large: 238M
compute:
  FNet-Base: 62 GFLOPs @ 512 tokens
  FNet-Large: 217 GFLOPs @ 512 tokens
license: Apache-2.0
sinnd: faithful
---

# FNet

FNet replaces the self-attention sublayer of a Transformer encoder with a standard, unparameterized
Fourier Transform: the real part of a 2D DFT along the sequence and hidden dimensions mixes the
tokens, and only the feed-forward networks keep weights. It reaches 92% (Base) and 97% (Large) of
the GLUE accuracy of its BERT counterparts while the Base model trains 80% faster on GPUs and 70%
faster on TPUs at 512 tokens. On GPUs it was the fastest model of the paper's Long Range Arena
comparison at every length.

## Purpose and applications

The motivation is the same one that produced the other efficient Transformers: the `n × n` attention
matrix is what makes the encoder quadratic in the context length. Sparse patterns and low-rank or
kernel approximations reduce the cost with learned or sampled structure. FNet asks a stronger
question, whether the token mixing needs to be learned at all. It first shows that two dense linear
maps, one along the sequence and one along the hidden dimension, are a competent replacement (the
*Linear* encoder of §4.1), then replaces the learned maps by the fixed DFT and loses only 0.3 GLUE
points on Base. The result is attractive where encoders are trained on large corpora at long inputs:
the mixing sublayer has no parameters to store, no attention matrix to materialize and an
`O(n log n)` FFT, so on GPUs training is faster and needs less memory than the Transformer, the
Linear encoder and Performer at every sequence length of the study (Table 4b). On TPUs Performer is
faster for long texts.

The model is an encoder for masked-LM pre-training and GLUE fine-tuning, so it is used where BERT is
used: sentence-pair and single-sentence classification, and, through the LRA experiments, as a
long-sequence text encoder. The released material is the JAX/Flax code and pre-trained checkpoints,
all for 512 tokens: FNet, Linear and BERT in both sizes, Random and FF-only as Base. The mixing has
no learned weights, so only the position table limits the length.

## Key innovations

- **Token mixing without attention, and even without weights**: a structured linear map is enough
  for the feed-forward layers to see all tokens. Removing the mixing entirely (the FF-only encoder)
  collapses GLUE to 49.3, and two *random* fixed matrices reach only 56.6, so the structure of the
  transform matters, not just the fact that it mixes.
- **The 2D DFT as the mixing sublayer** (Eq. 3): one 1D DFT `F_seq` along the sequence dimension,
  one `F_h` along the hidden dimension, and the real part taken once at the end,
  `y = Re(F_seq(F_h(x)))`. Advantages over attention are that the transform has no parameters, its
  two 1D DFTs commute so their order is immaterial, and the real part keeps the rest of the network
  real-valued.
- **Frequency-domain view of an encoder**: alternating Fourier sublayers and feed-forward
  multiplications are alternating transforms and convolutions (the multiplication by the
  feed-forward weights in the frequency domain is a convolution in the time domain). The authors
  call this an intuition, since the residual connections and the real part break the exact
  correspondence. The transform also carries the positions in its indices `n, k`: FNet performs just
  as well without position embeddings, yet the model keeps them for a clean comparison with BERT.
- **A parameter-free mixing layer changes the efficiency balance**: 83M parameters for Base against
  112M for BERT, 63% of BERT's forward FLOPs, and 11 ms against 136 ms of mixing-layer training time
  per GPU batch of 64 (12.2×, Table 8). For small, fast models FNet and the Linear encoder define
  the frontier of speed and accuracy (Figure 2), for larger ones BERT and the hybrid.

## Architecture

The reference variant is FNet-Base of §4.1: the BERT-Base geometry, pre-trained on C4 with a 32,000
token SentencePiece vocabulary instead of WordPiece.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids and segment ids, up to 512 tokens | `[N, T]`, `[N, T]` |
| Embedding | word 32,000 × 768 plus position 512 × 768 plus segment 4 × 768, layer norm, then a 768 × 768 dense map | `[N, T, 768]` |
| 12 blocks | 2D DFT sublayer, residual and layer norm, then the 3,072-wide GELU network, residual and layer norm | `[N, T, 768]` |
| Masked-LM head | 768 × 768 dense, GELU, layer norm, decoder tied to the word table plus a bias | `[N, T, 32000]` |
| Next-sentence head | first token, 768 × 768 dense, tanh, 768 × 2 dense | `[N, 2]` |

The Fourier sublayer acts on the full `[sequence, hidden]` matrix of every example, so both axes are
mixed at once and every position sees every other position after one block; there is no mask and no
head split. The feed-forward network is the usual two dense layers with a GELU in between, and the
block is post-norm, exactly as in BERT. The extra 768 × 768 dense layer after the embedding layer
norm (`hidden_mapping_in` in the official code) decouples the embedding width `d_emb` from the model
width `d_model`; at Base both are 768.

## Features

- Encoder only, masked-LM pre-training and per-task fine-tuning; the released checkpoints are Base
  (12 layers, 768 wide, 12 heads) and Large (24, 1024, 16 heads), both with `max_seq_length` 512 and
  up to four segments.
- No parameters and no mask in the mixing sublayer: the cost is `O(n log n)` in the length with the
  FFT, and memory does not grow with `n²` (Table 4b: 0.8 GB at 512 and 7.4 GB at 8,192 tokens
  against 1.6 GB at 512 for the Transformer, which runs out of memory at 4,096).
- The padding mask is accepted but ignored by the Fourier sublayer, as in the official code, so
  padded positions are mixed into the real ones: the result of a text depends on the padding after
  it, and short texts have to be padded to 512 tokens as in training.
- The tokenizer is a SentencePiece model with 32,000 entries trained on 100 million sentences of C4.
  The weights are released as Flax checkpoints and, for FNet, in Hugging Face `transformers`.
- Stable training: the models without parameters in the mixing layer (FNet, Random, FF-only) are
  more stable than BERT and the Linear encoder, whose Large model suffers from instabilities.

## Compute and data

- **Training data:** C4 (Raffel et al., 2020), the 750 GB cleaned Common Crawl corpus; the
  SentencePiece vocabulary was trained on 100 million sentences of it.
- **Training cost:** 1 million steps as in BERT, batch 256 on 4 × 4 TPU v3 chips or 64 on 8 V100
  GPUs; 169 ms per GPU batch of 64 against 305 ms for BERT-Base (1.8× faster), 128 ms against 213 on
  TPU (1.7×), and 62 GFLOPs per example against 98 (63%).
- **Results:** GLUE validation average 76.7 for FNet-Base and 81.9 for FNet-Large, against 83.3 and
  84.7 for the BERT counterparts and 80.6 / 83.6 for the hybrid with two attention layers. The
  largest gaps of Base on single tasks are MNLI (72/73 against 84/81), QNLI (80 against 91) and
  STS-B (79 against 89), while SST-2 is better than BERT (95 against 93) and CoLA 4 points behind.
  On Long Range Arena the average is 55.30 against 55.83 for a Transformer, with Path-X failed by
  both; FNet is the fastest model at every length on GPUs (2.0× to 3.2× the Transformer's training
  steps per second where the Transformer fits, Table 4b).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FNet-Large | 2021 | 24 layers, 1,024 wide, 16 heads, 4,096-wide feed-forward: 81.9 GLUE, 238M parameters | — |
| FNet-Hybrid | 2021 | the last two Fourier sublayers replaced by self-attention: 80.6 Base / 83.6 Large, 97% / 99% of BERT | — |
| Linear encoder | 2021 | two learned dense maps, one per axis, in place of the DFT: 77.0 GLUE Base with 94M parameters | — |
| Random encoder | 2021 | two fixed random matrices as the mixing: 56.6 GLUE, i.e. structure matters | — |
| FF-only encoder | 2021 | the mixing sublayer removed: 49.3 GLUE | — |
| Hartley transform | 2021 | `H = Re{F} - Im{F}` instead of the real part: equal accuracy, 76.7 | — |
| Hadamard / DCT | 2021 | ±1 roots or a cosine basis: about 2% and 4% below FNet | — |
| GFNet | 2021 | vision counterpart: 2D FFT, a learned elementwise filter in the frequency domain, inverse FFT; global filtering at `O(n log n)` | — |
| MLP-Mixer | 2021 | token mixing by a learned MLP over the patch axis instead of a Fourier transform | [MLP-Mixer](mlp-mixer.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the encoder block that is kept) and
  [BERT](bert.md) (the geometry, embeddings, objective and GLUE protocol); Synthesizer (Tay et al.,
  2020), whose Random Synthesizer uses fixed random token-mixing matrices and which are related to
  the paper's Linear and Random encoders.
- **Successors:** FNet-Hybrid (the last two Fourier sublayers replaced by attention, 97% / 99% of
  BERT) and the vision frequency-domain models (GFNet, 2021).

## Strengths and weaknesses

### Strengths

- Very cheap token mixing: no parameters, no attention matrix, one FFT per block.
- 80% faster pre-training and 1.8× faster inference than BERT-Base on GPUs at 512 tokens, with a
  smaller memory footprint that does not grow quadratically with the length.
- More stable in training than the Linear encoder and BERT, whose Large versions vary between runs,
  and at the best trade-off of speed and accuracy for small models.
- Mixes every position with every other position in one layer and needs no positional encoding in
  principle, so the receptive field is global from the first block.

### Weaknesses

- About 6.6 GLUE points (8%) below BERT-Base and 2.8 below BERT-Large: the mixing is neither task
  nor token dependent, and the paper shows the gap is not a parameter-count effect (BERT-Base beats
  FNet-Large on the MLM pre-training metrics with half the parameters).
- The 80% speed-up is a whole-model number; the Fourier sublayer alone is an order of magnitude
  faster than attention (Table 8), but the shared feed-forward networks leave FNet at 63% of BERT's
  FLOPs rather than at a fraction.
- The transform is fixed and mixes the whole sequence. It cannot form the sharp, input-dependent
  patterns of softmax attention, and a decoder would need a causally masked DFT matrix, which rules
  out the plain FFT; the paper leaves that to future work.
- Padding is ignored by the mixing sublayer, so padded tokens pollute the transform; and on TPUs the
  FFT is faster than the DFT matrix only above 4,096 tokens.
- LRA's Path-X is failed by every model of the study, including FNet, so the average rests on the
  other five tasks.

## SiNND

```sinnd
import std.nn

layer FourierMixing(x: [N, T, D]) -> (y: [N, T, D]) {
    """
    Fourier sublayer (paper Eq. 3): the real part of the Fourier transform of `x` along the
    channels and along the text, without a factor and without parameters.
    """
    channels = DFT(Unsqueeze(x, axis=-1), axis=2)              # [N, T, D, 2]: both parts
    y = DFT(channels, axis=1)[..., 0]
}

layer FNetBlock(x: [N, T, D]; hidden: int) -> (y: [N, T, D]) {
    """
    Encoder block of Figure 1: the Fourier sublayer and a feed-forward network, each added to its
    input before a layer norm.
    """
    h = LayerNorm(x + FourierMixing(x), eps=1e-12)
    y = LayerNorm(h + MLP(h; hidden, act=GELU(; approximate=:tanh)), eps=1e-12)
}

model FNet(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T]; vocab: int = 32000,
           dim: int = 768, layers: int = 12, hidden: int = 3072, max_length: int = 512,
           segments: int = 4) -> (mlm: [N, T, vocab], nsp: [N, 2]) {
    """
    FNet-Base with both heads of pre-training: `mlm[:, t]` scores the token that belongs at place
    `t`, `nsp` whether the second text follows the first. `ids` starts with `[CLS]`, `types` is
    the number of the segment of every token.
    """
    param words: [vocab, dim]
    """Token vectors, also the matrix of the masked-LM head."""
    param positions: [max_length, dim]
    param kinds: [segments, dim]
    param bias: [vocab]
    h = Gather(words, ids) .+ positions[0:T] .+ Gather(kinds, types)
    h = Linear(LayerNorm(h, eps=1e-12), out=dim)
    for i in 0:layers {
        h = FNetBlock(h; hidden)
    }
    nsp = Linear(Tanh(Linear(h[:, 0], out=dim)), out=2)
    h = LayerNorm(GELU(Linear(h, out=dim), approximate=:tanh), eps=1e-12)
    mlm = h * words' .+ bias
}
```

- **Fidelity:** faithful to the released FNet-Base with both heads of the pre-training. The
  masked-LM head scores all places, the official code only the masked ones. Left out: dropout, the
  choice of the masked tokens, the tokenizer and the classification head for GLUE, which is one
  linear layer on the output of the `tanh`.
- **Fourier transform:** both transforms are complex and unscaled, as `fftn` in the official code;
  the factor `1/√N` of the paper's Equation 2 is not in the code. The GELU is the tanh
  approximation, the default of Flax.
- **Checked:** with the released weights the scores differ by at most 3.2e-3 (range -24 to 20) from
  `transformers` for texts of 77 and 512 tokens, with the same most probable token everywhere. "He
  opened the [MASK] and went inside", padded to 512 tokens, gives "door".
- **Parameters:** 83,486,722, as in the released file: token table 24,576,000, 12 blocks of
  4,725,504, and embedding and heads.
- **Std ops:** `DFT`, `Unsqueeze`, `LayerNorm`, `MLP`, `GELU`, `Gather`, `Linear`, `Tanh`.
- **Local layers:** `FourierMixing` and `FNetBlock`.
- **ONNX:** exports with `sinnd-onnx`: 197 nodes, 24 of them `DFT`.

## References

- **Paper:** James Lee-Thorp, Joshua Ainslie, Ilya Eckstein, Santiago Ontañón, "FNet: Mixing Tokens
  with Fourier Transforms", NAACL 2022. <https://arxiv.org/abs/2105.03824>
- **Code:** <https://github.com/google-research/google-research/tree/master/f_net> (JAX/Flax)
- **Reference implementation:** `FNetForPreTraining` in Hugging Face `transformers`; released models
  <https://huggingface.co/google/fnet-base> and <https://huggingface.co/google/fnet-large>
- **Further reading:** Yi Tay et al., "Synthesizer: Rethinking Self-Attention in Transformer
  Models", 2020 <https://arxiv.org/abs/2005.00743>; Yongming Rao et al., "Global Filter Networks for
  Image Classification", NeurIPS 2021 <https://arxiv.org/abs/2107.00645>; Yi Tay et al., "Long Range
  Arena: A Benchmark for Efficient Transformers", ICLR 2021 <https://arxiv.org/abs/2011.04006>
