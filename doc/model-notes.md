# Writing and checking model sheets

**Status:** Version 1.0.0 (2026-12-29)

Findings from writing the sheets of `kb/`: how to find and check facts, how to compare a block with
a reference, idioms that work in SiNND, limits of onnxruntime, and traps in papers and official
code. The template and the rules of a sheet are in [`model-sheet.md`](model-sheet.md), the helper
scripts in [`scripts/README.md`](../scripts/README.md). What concerns a single model is in the notes
of its sheet. Tool versions: onnxruntime 1.32, `transformers` 5.26, PyTorch 2.15.

## Sources

- Every number, date, name and comparison comes from a fetched source or is computed from the graph,
  never from memory. A plausible title with the arXiv id of another paper is the most common error:
  open every link and compare title and authors.
- Read papers as local text (`pdftotext -layout`). Tables come out scrambled;
  `pdftotext -raw -f <p> -l <p>` keeps their rows intact. Figures need a rendered page (`pymupdf`).
- Prefer the official code at a fixed commit to the paper, and the released launch settings and
  configuration files to the defaults of the code. A checkpoint may hold its own configuration,
  which beats the files of the repository.
- Crossref confirms journals and venues when a publisher's page refuses scripts.
- Sources that refuse scripts, and what works instead:

| Source | Alternative |
|---|---|
| Nature, PMC, Springer | Europe PMC: `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC<id>/fullTextXML` (not for every article) |
| Supplement of a paywalled paper | `static-content.springer.com`, the Wayback Machine, or the bioRxiv preprint (`.../<id>/DC1/embed/media-1.pdf`) |
| OpenReview | page of a coauthor or repository of a university; else a browser |
| ACM | a browser |
| Google Drive | `gdown`; single files of a zip archive by range requests |
| Hugging Face, many small requests | answers 429: ask for the storage address once, then use range requests |
| arXiv | answers 429 after about 20 papers in a row: wait, never fetch in parallel |
| Deleted repositories | old forks (`/repos/<owner>/<repo>/forks?sort=oldest`); compare two independent ones |

## Checkpoints

- Downloaded code is read, not executed. Load `.pth` files with `torch.load(weights_only=True)`;
  files with foreign classes or in the format before zip need a restricted unpickler.
- A `.pt` file is a zip archive: its `data.pkl` alone, read by range requests, gives all tensor
  names, shapes and the exact total without the weights. Values of small tensors can be read the
  same way.
- Not counted as parameters: buffers, tied copies (compare the bytes), running statistics, stored
  masks and index tables. Files can hold raw weights and their moving average: note which one a
  number belongs to. "Training states" can contain the weights.
- Modules with the old `weight_norm` hold stale `weight` values after `load_state_dict` until the
  first forward pass.
- A module-by-module comparison of parameter counts finds missing input features. The counts of all
  sizes in a paper's table settle open questions about the structure: tied output layers,
  feed-forward factors, layers that the text leaves out. A stated count may belong to another size
  than the text around it, and may include modules that are built but never used.
- Weights after a flatten of NHWC maps must be permuted for NCHW.

## Comparing with a reference

- Reference, in this order: a released ONNX file, the authors' package, `transformers`, `timm`,
  `torchvision` or `diffusers` where they implement the same variant, an own transcription of the
  official code. A transcription of the block itself proves nothing.
- Use released weights if they fit. Else use random weights at a reduced size with every option
  active and at least two input shapes: a model with fewer options or a length that is a multiple of
  the patch hides errors.
- `transformers` builds tiny random configurations of huge models, which check every path. Large
  models load with `torch.device("meta")` and `load_state_dict(assign=True)`; `inv_freq` and
  `position_ids` must then be set.
- Above 2 GiB, export with `--weights inputs` and feed the arrays. Initializers and inputs are in
  the order of first use; a declared `param` comes first. A `state` stays an initializer.
- Scale random weights so that outputs stay moderate. Exaggerated weights amplify rounding, random
  recurrent loops can be chaotic (compare the reference in 32 and 64 bits first), and invertible
  flows need couplings near the identity.
- Replace random ops by graph inputs or constants and give the reference the same values. Draw real
  samples too: one noise tensor reused in all steps compares well but gives no image. `top_k=1`
  makes a sampler greedy.
- Transcribe the generation loop, not only the network. Equal tokens with slightly different scores
  are a real error, such as a state that beam search does not reorder. Sampled tokens can flip at
  near ties: compare several seeds. Free-running decoders drift apart: compare the first steps.
- Compare only what the model defines: not masked output positions, nor padded rows whose attention
  scores are all `-1e5`.
- In-place operations of PyTorch overwrite NumPy views of hooked outputs: copy them.
- Models without released weights can be trained on the authors' data. Choose the training length on
  data outside the test, run several seeds, and if the result is below the paper's, train a baseline
  of the authors in the same pipeline: it tells the block from the training.

## SiNND idioms

Basic pitfalls with their error codes are listed in [`scripts/README.md`](../scripts/README.md).

### Numbers and shapes

- `arange(T, step=1.0)` gives float positions with the provable length `T`; `arange(T, start=0.0)`
  has an unknown length. `arange(G, step=s)` stops at `G`: the first `G` multiples of `s` are
  `arange(G, step=1.0) * s`, and `1, 2, ...` is `arange(G, step=1.0) + 1.0`.
- `full` and `const` give floats. Integer tensors: `Expand(arange(k + 1, start=k), [N, n])` (all
  `k`), `zeros_like`, `Expand(arange(1), ..)` (zeros). `W0004` shows a cast; an integer that enters
  a float formula is best cast by a small layer with a `@dtype(:float32)` input.
- Whole numbers from floats without a cast: count borders, `Sum(Where(x .>= borders, 1, 0))`.
- `const` of integers is a float in products. `ScatterND` into integers gives floats: scatter
  floats, then `round`. A routing table is a float `state` compared with `arange(E, step=1.0)`.
- A length that can be negative for the tools needs `max(0, ...)`, else shapes become `_`.
- A dim is bound by its first use alone: `[N, lags + T]` cannot bind `T`. Sizes of weights must be
  hyper-parameters (`E0095`). Output dims may be expressions.
- A length that depends on values: `Unique(min(arange(max, step=1.0), longest - 1.0)).values`.
  `arange` fails for such a dim: compute a fixed number of steps and mask them.
- `random_normal` and `random_uniform` need concrete sizes; for others use the `_like` form of
  `zeros([..])`.
- Slices are `start:step:end`. `^` and `/` of integers are static, and `/` must divide exactly.
- Missing values: `x .== x` is false for NaN.
- `max(0, k + 1 - T)` works as symbolic padding. `Pad` takes all begins, then all ends.
- Reversal is `Gather(x, T - 1 - arange(T))`, see *onnxruntime*.

### Layers and control flow

- A layer without tensor inputs is called as `Layer(; size)()`. A layer passed as a hyper-parameter
  takes no further hyper-parameters at the call; choose between layers with an `enum`.
- `let` with a layer, and a layer value passed as a hyper-parameter, share the weights. For weights
  of its own pass the template inline (`network=GatedMLP(; hidden)`).
- A shared `LayerNorm` binds its shape at the first call (spec §9.2, `W0014`): wrap it in a small
  layer if a later call has another length.
- Names bound in only one branch of an `if` are unknown after it: write the whole expression per
  branch, or call a `let` instance in both.
- A name assigned in a loop that also exists outside is carried. If its shape changes in a `scan`,
  the checks pass and only onnxruntime fails: use a new name. A static `for` may change the shape.
- A static `for` unrolls: use it for layers, never for tokens. Long sampling and recycling loops are
  a `scan`, loops with an end condition a `while`. All inputs of a `scan` share one `axis`.
- Skip connections come from `(us, vs) = for ... yield (u, v)` and are indexed statically. Lists
  that may be empty start from `zeros([0, ...])` and `Concat`; the same way caches grow in a static
  `for`.
- Several scales go through a layer as one tensor `[B, sum(lengths), D]`, since only ops can have a
  variadic output. `Split(x, lengths; axis=1)` takes a static tuple.
- Widths of layers: `widths: (int...)` with `for width in widths`. A trailing comma is not allowed
  in tuples for `-D`.
- Schedules of samplers are static loops with `const`. Compute them as the official code does, in
  the same precision.

### Patterns to copy

| Pattern | Sheet |
|---|---|
| Decoder with rotary positions, forward and generating model | [LLaMA](../kb/llama.md) |
| Kept keys and values | [Mistral](../kb/mistral.md) (window), [Chronos](../kb/chronos.md) (`scan`), [Moshi](../kb/moshi.md) (growing), [π0](../kb/pi0.md) (read only) |
| One mixer for forward and generation, states in and out | [Mamba](../kb/mamba.md), [BASED](../kb/based.md) (states of different shapes) |
| Beam search | [Seq2seq](../kb/seq2seq.md), [BART](../kb/bart.md), [Florence-2](../kb/florence-2.md) |
| Greedy decoding of CTC | [wav2vec 2.0](../kb/wav2vec-2.md) |
| YaRN angles | [DeepSeek-V3](../kb/deepseek-v3.md); without rounding in [gpt-oss](../kb/gpt-oss.md) |
| Images put into a text | [LLaVA](../kb/llava.md), [Qwen-VL](../kb/qwen-vl.md) (M-RoPE) |
| Stacked experts that keep the graph small | [DeepSeek-V4](../kb/deepseek-v4.md) |
| Sampler that takes its network as a `layer` | [Imagen](../kb/imagen.md) |
| U-Net, autoencoder of latent diffusion | [Latent diffusion](../kb/latent-diffusion.md) |
| Causal and mirrored padding of sounds | [EnCodec](../kb/encodec.md) |
| Mel spectrogram | [CosyVoice](../kb/cosyvoice.md), [ImageBind](../kb/imagebind.md) (Kaldi) |
| Lengths from predicted durations | [FastSpeech](../kb/fastspeech.md), [VITS](../kb/vits.md) |
| Batches of graphs, set pooling, relations | [GIN](../kb/gin.md), [MPNN](../kb/mpnn.md), [R-GCN](../kb/r-gcn.md) |
| Spherical harmonics, Clebsch-Gordan coefficients | [MACE](../kb/mace.md) |
| Nearest neighbors without `ScatterND` | [RFdiffusion](../kb/rfdiffusion.md) |
| Tree search | [MuZero](../kb/muzero.md) |
| Draws: categorical, negative binomial, Student's t, truncated normal | [A3C](../kb/a3c.md), [DeepAR](../kb/deepar.md), [Lag-Llama](../kb/lag-llama.md), [OmniAnomaly](../kb/omnianomaly.md) |
| Kalman filter, Cholesky factor | [Deep state space model](../kb/deep-state-space.md) |
| Queue of past states for dilated recurrences | [ES-RNN](../kb/es-rnn.md) |
| Two-dimensional real Fourier transform | [Fourier neural operator](../kb/fourier-neural-operator.md) |

A layer that several sheets repeat keeps its name and code, unless the released models differ.

## onnxruntime

- `Gather(x, arange(-1, start=T - 1, step=-1))` becomes an empty `Slice` in the extended
  optimizations: reverse with `T - 1 - arange(T)`.
- `ScatterND` with a reduction and repeated indices is wrong on several threads, which large inputs
  show first. It is part of `SegmentReduce` and `ISTFT`: set `intra_op_num_threads = 1`.
- There are no kernels of opset 22 for the random ops, `RoiAlign` and some others: export with
  `--opset 21`.
- `Attention` needs masks with the full query dim (`[N, 1, L, L]`) and fails with an empty query.
  Rows without any key need a finite `-1e30` instead of `-inf`. The mask is additive: a boolean one
  gives wrong numbers.
- A `Scan` over 0 steps crashes without a message.
- Its float `DFT` has relative errors of 1e-5 to 2e-4 at lengths that are no power of two and is
  slow there: pad to a power of two, compare with a tolerance, or export with `--opset 18`, whose
  matrices are exact to 1e-6.
- Two sessions of 1 GB models need `enable_cpu_mem_arena=False` and `enable_mem_pattern=False`.
- Random integer inputs can make `Mod` divide by zero, and int64 products overflow as in PyTorch.

## Traps in official code and papers

### Defaults of frameworks

- Flax: `gelu` is the tanh form, `GroupNorm` and `LayerNorm` have `eps` 1e-6.
- TensorFlow: `SAME` pads only the end for even sizes with stride 2; LSTM cells add 1 to the forget
  bias and have one bias vector per layer (std `LSTM` has two); the GRU applies the reset gate
  before the product; batch normalization without `training=True` keeps mean 0 and variance 1;
  RMSprop of version 1 starts its mean square at 1.
- GELU: the original BERT was trained with the exact form, its code has the tanh form since 2019.
- `L2Normalize`: `:max` is PyTorch's `normalize`, `:inside` the form of the DeltaNet family, `:add`
  is `norm + eps`.
- U-Nets of latent diffusion have GroupNorm `eps` 1e-5 in residual blocks and 1e-6 in spatial
  transformers. `diffusers` differs from the official code in DiT, SVD, CogVideoX and in the
  position table of SD3, and stores scale and shift in the other order.
- Ports can use other scales: `transformers` returns ESMFold's pLDDT in 0 to 1, the original in 0 to
  100.

### Code

- `ReLU(inplace=True)` inside a residual sum changes the sum: it adds `ReLU(x)`, not `x`.
- Look at how a loss is built: gradients may be cut, and a prior may never enter the loss.
- `view` behind a permutation scrambles the axes in several forecasting repositories (FEDformer),
  and calendar features can belong to other windows (TimeMixer).
- Two reversals can cancel: read the whole chain before believing that an axis is reversed.
- Mel filters in a checkpoint can belong to another sampling rate than the sound (CLAP, StyleTTS 2):
  compare them with the configuration.
- Programs that keep keys and values can give other results than reading the whole input again, for
  example when they scale only the new part (Timer).
- Check `rope_scaling`: it changes short texts too (DeepSeek-V3, Llama 3.1).
- The input scaling follows the extent of the data, not the nominal domain (PINN).
- Schedules may count steps instead of epochs, the last test batch may be dropped, `num_layers` may
  count sizes instead of blocks, and layers may be built but never used.
- Constants that look neutral (clips, context inputs, padding of 2 in a patch convolution) are part
  of the model: compare with released weights.
- Fixed draws of another framework's random generator are not reproducible: declare them as
  parameters.

### Results in papers

- Check to which variant, size or row of an ablation table a number belongs.
- Main tables may show the best of several runs, or models with different input windows: compare
  only equal settings, and look for error bars in the appendix.
- Compare ensembles with ensembles, and look at the baseline: a constant forecast or random anomaly
  scores can reach high values (point-adjusted F1).
- "Human-level" and similar words need the criterion of the paper.

## Decisions about `std`

- Scaled rotary embeddings (YaRN, NTK, Llama 3, M-RoPE) are local layers; std `RotaryCache` has the
  plain angles.
- Attention layers of language models with rotary positions, normalized queries or gates stay local
  around `ScaledDotProductAttention`; RWKV and mLSTM stay local.
- Depthwise-separable convolutions and squeeze-and-excitation stay local: the variants differ in
  widths, activations and gates.
- Weight normalization is written out, since its order of operations differs from `L2Normalize`.
- `ScaledDotProductAttention` caps the scores first and then masks. A causal `window` sees
  `i - window < j <= i`, else `|i - j| <= window ÷ 2`. `softcap = 0.0` disables the cap, as in ONNX.
- `MaxUnpool` exports as `ScatterND` into zeros, because onnxruntime rejects outputs below the
  default size.
- `SegmentReduce` gives 0 for empty segments, 1 for `:mul`.
- `IRFFT` takes fewer bins than `length ÷ 2 + 1`; the rest is zero.
- Known gaps of the importer: the decomposition of `ScaledDotProductAttention` is not raised, and a
  foreign `RotaryEmbedding` with `rotary_embedding_dim=0` imports as a custom op.
