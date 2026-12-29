---
name: Independently Recurrent Neural Network
aliases: [IndRNN, Deep IndRNN]
authors: [Shuai Li, Wanqing Li, Chris Cook, Ce Zhu, Yanbo Gao]
organization: [University of Wollongong, University of Electronic Science and Technology of China]
published: 2018-03-13
venue: CVPR 2018
field: sequence
fields: [language, vision/video]
tags: [rnn, recurrent, elementwise-recurrence, relu, gradient-flow, long-sequences, deep-rnn, sequential-mnist, language-model, action-recognition]
parameters:
  Sequential MNIST (6 x 128): 86K
  Adding problem (2 x 128): 17K
sinnd: faithful
---

# Independently Recurrent Neural Network

A recurrent layer whose recurrent connection is one weight per neuron applied with the Hadamard
product instead of a full matrix: the neurons of a layer evolve independently, the gradient carried
back through time depends on a single scalar per neuron instead of a matrix product, and the layer
trains robustly with ReLU. Stacked plain or with residual connections, IndRNNs read sequences of
over 5,000 steps and reach 21 layers, and they beat RNN and LSTM models on the adding problem,
sequential MNIST, character-level language modelling and skeleton action recognition.

## Purpose and applications

An RNN hides a matrix product inside its recurrence, `h_t = σ(W x_t + U h_{t-1} + b)`: the state of
every neuron is mixed with all others, so step `t` waits for step `t - 1` and the gradient
backpropagated through time is a product of `U` and the activation Jacobian. The eigenvalues of `U`
decide between vanishing and exploding gradients, and because they can move during training even
when every entry of `U` moves little, training is sensitive to the initialization and the learning
rate (§3.1). LSTM and GRU add gates, but their sigmoid and `tanh` nonlinearities decay the gradient
over layers, so deep stacks stay hard to train; and mixing the state in every step makes the
behaviour of a single neuron hard to interpret.

IndRNN replaces `U h_{t-1}` by `u ⊙ h_{t-1}` with one recurrent weight per neuron (Eq. 2). The
recurrent Jacobian is diagonal, so the gradient is `u^(T-t)` times a product of bounded activation
derivatives (Eq. 4); bounding `|u|` bounds the gradient directly, and `u = 0` forgets while
`|u| ≈ 1` keeps a long-term memory, so different neurons learn different memory lengths. Cross-
channel information moves to depth: two stacked layers can represent a vanilla RNN whose recurrent
matrix is diagonalizable (§4), and the same stack can be made residual, dense, or preceded by a
convolution. The paper uses that to process 5,000-step sequences, train 21-layer language models,
and classify skeleton action sequences; the follow-up paper measures one layer as 4.3, 7.6 and 12.9
times faster than a cuDNN LSTM for 256, 512 and 1,024 steps.

## Key innovations

- **Per-neuron recurrent weights** (Eq. 2-3): each neuron `n` reads only its own state,
  `h_{n,t} = σ(w_n x_t + u_n h_{n,t-1} + b_n)`, so the layer has no recurrent matrix and its
  parameters are `M × N + N` instead of `M × N + N × N` for input width `M` and `N` neurons.
- **Regulated gradient through time** (§3.1, Eq. 4): the gradient of one neuron is
  `∂J/∂h_{n,T} · u_n^(T-t) · Π σ'_{n,k}`, so its exponent is a scalar that can be constrained
  directly; with ReLU, `|u_n| ∈ [0, γ^(1/(T-t))]` prevents exploding gradients and still allows a
  long memory.
- **ReLU-safe deep stacks** (Fig. 1, §4.1): because the recurrence needs no saturating gate, the
  layer can use ReLU and be stacked; batch normalization before or after the activation, residual
  (pre-activation) shortcuts over the input-processing layers and a convolutional input give
  networks of up to 21 layers.
- **Interpretable neurons** (§5.1.1): since neurons do not interact inside a layer, their
  activations can be analysed one by one; on the adding problem the first layer picks out the two
  numbers to sum and one second-layer neuron keeps the long-term memory, and that neuron alone
  solves the task after fine-tuning only the readout.

## Architecture

A layer projects the input for every timestep in one batched multiplication ("weight" in Fig. 1a),
optionally normalizes the projection or the activation, and then runs the scan of Eq. 2. Reference
variant: the sequential-MNIST classifier of §5.2 — the 784 pixels of a digit arrive one per step,
six layers of 128 neurons with batch normalization after each layer, and the last output state
decides the class through a linear layer and a softmax.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 28x28 MNIST pixels presented one per step | `[N, 784]` |
| Layer input | linear projection of all steps, with bias | `[N, 784, 128]` |
| Recurrence | `h_t = ReLU(proj_t + u .* h_{t-1})` over the time axis | `[N, 784, 128]` |
| Normalization | frame-wise batch norm over batch and time | `[N, 784, 128]` |
| Stack | five more layers with fresh weights | `[N, 784, 128]` |
| Output | last state, linear layer, softmax | `[N, 10]` |

## Features

- Causal and streaming: the state is one vector of `hidden` values per layer.
- Parameter-efficient: the recurrent part is `hidden` weights instead of `hidden²`; the paper's
  two-layer 128-neuron model on the adding problem has 17K parameters against 16K for a plain RNN
  and 67K for an LSTM.
- Parallel over time in the projection: `W x_t` for all `t` is one matrix multiplication, and the
  recurrence is a channel-wise scan with one multiply-add per neuron and step.
- ReLU with a regulated recurrent weight, no gates and no saturating nonlinearity on the state,
  which keeps the gradient from decaying over layers.
- Depth options of the release: plain stack, pre-activation residual blocks, dense concatenation of
  earlier layer outputs, batch normalization before or after the activation, and a convolutional
  input processing.
- The state can be initialized from a previous chunk, which the language-model runs of the release
  use.

## Compute and data

- **Training data:** sequential and permuted MNIST, 60K training and 10K test digits, 784 steps; the
  adding problem, generated online at every batch; character-level Penn Treebank with 50- and
  150-step sequences; word-level Penn Treebank with a 10K vocabulary; NTU RGB+D, 56,880 skeleton
  sequences of 60 action classes, 20 frames per input.
- **Training cost:** Adam at 2e-4 for the ReLU models (1e-5 for the unstable IRNN baseline),
  learning rate reduced tenfold every 600K steps on MNIST. The paper reports no hardware and no
  training time.
- **Results:** sequential MNIST 1.0% error and permuted MNIST 4.0% (6 layers x 128) against 1.8% and
  12% for an LSTM; the adding problem converges at 5,000 steps, while LSTM and IRNN already fail at
  1,000; char-level Penn Treebank 1.26 bits per character (6 layers x 2,000, 50 steps) and 1.23 (150
  steps), 1.21 and 1.19 with residual stacks (21 and 11 layers); word-level Penn Treebank 65.3 test
  perplexity (11 residual layers); NTU RGB+D 81.80% cross-subject and 87.97% cross-view (6 layers x
  512), 78.58% and 83.75% with four layers. The official logs show 99.04% on sequential MNIST for
  six layers.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Residual IndRNN | 2018 | Fig. 1b: pre-activation identity over each layer (or over a stack of input-processing layers); 21 layers on char PTB, 11 on word PTB | — |
| Dense IndRNN | 2019 | every layer's output concatenated onto every later layer's input, as in DenseNet; from the follow-up paper | — |
| BN before activation | 2018 | frame-wise batch norm on the projection (BN then ReLU) instead of on the activation; recommended when the state is carried across batches | — |
| Convolutional IndRNN | 2018 | `W x_t` replaced by a convolution over the input, and the state processing kept elementwise; proposed, not evaluated | — |
| Deep IndRNN | 2019 | follow-up study of the same cell with residual and dense stacks and a fast CUDA kernel | — |
| QRNN | 2016 | masked convolution computes the features for all steps, a parameterless elementwise pooling carries the state; the same "parallel over time" split | [QRNN](qrnn.md) |
| SRU | 2017 | point-wise gated recurrence with a highway skip; gates replace the free recurrent weight | [SRU](sru.md) |
| minGRU / minLSTM | 2024 | gated recurrence with an independent state per channel, linear, so that a parallel scan can train it | [minGRU / minLSTM](min-rnn.md) |
| LSTM / GRU | 1997 / 2014 | gated matrix recurrence, the baseline IndRNN replaces | [LSTM](lstm.md), [GRU](gru.md) |

## Lineage

- **Predecessors:** the [Elman RNN](elman-rnn.md) and the [LSTM](lstm.md) / [GRU](gru.md) gated
  recurrences; IRNN (Le et al., 2015) and the scaled orthogonal RNN, which first made ReLU recurrent
  networks trainable by controlling the recurrent matrix; recurrent batch normalization (Cooijmans
  et al., 2016) for the normalization placement; the [Unitary RNN](unitary-rnn.md), which bounds the
  gradient by its recurrent matrix.
- **Successors:** Deep IndRNN (2019). Elementwise state updates without mixing inside the loop are
  also found in the gated recurrences of [minGRU / minLSTM](min-rnn.md) and in [Mamba](mamba.md).

## Strengths and weaknesses

### Strengths

- Long memory without gates: the adding problem at 5,000 steps, where LSTM and IRNN fail from 1,000
  steps on.
- Over 10 times faster than a cuDNN LSTM on sequences of 1,024 steps with the official kernel.
- Far fewer recurrent parameters, and each neuron can be read, kept or removed on its own without
  changing the others' dynamics.
- ReLU-safe and deep: plain, residual and dense stacks of 6 to 21 layers with batch normalization,
  without the gradient decay of saturating gates.
- Streaming with a state of constant size.

### Weaknesses

- Neurons cannot exchange information inside a layer: two layers are needed to represent even a
  vanilla RNN with a diagonalizable recurrent matrix, and cross-channel dependencies cost depth.
- No gates: what a neuron keeps does not depend on the input. The initialization and the bound of
  the recurrent weights are part of the training recipe.
- Benchmarks are small (MNIST, Penn Treebank, NTU RGB+D) and the models are trained from scratch;
  the paper does not show a large-scale or pretrained result.
- The speed advantage needs the special kernel; on MNIST it is over 31 times faster than the plain
  PyTorch loop of the release.

## SiNND

```sinnd
import std.nn

layer IndRNNLayer(x: [N, T, I]; hidden: int) -> (h: [N, T, hidden]) {
    """
    Eq. 2 with ReLU: `h_t = ReLU(W x_t + u .* h_(t-1) + b)`. The recurrent weight `u` is a vector,
    so the units of a layer do not see each other.
    """
    param recurrent_weight: [hidden]
    state_t = zeros([N, hidden])
    h = scan drive_t in Linear(x, out=hidden), axis=1 {
        state_t = ReLU(drive_t + recurrent_weight .* state_t)
        yield state_t
    }
}

model IndRNN(pixels: [N, T]; hidden: int = 128, layers: int = 6, classes: int = 10)
    -> (prob: [N, classes]) {
    """
    The MNIST classifier of section 5.2, which reads one pixel per step. Every layer is followed by
    a batch normalization over the sequences and the steps.
    """
    h = Unsqueeze(pixels, axis=2)
    for i in 0:layers {
        h = BatchNorm(IndRNNLayer(h; hidden)')'
    }
    prob = Softmax(Linear(h[:, end - 1], out=classes))
}
```

- **Fidelity:** faithful: the MNIST classifier of §5.2 with 86,410 parameters, as in the script of
  the official code: input 640, 16,896 for each of the five other layers, output 1,290. The batch
  normalization follows the recurrence and has one mean and variance per neuron for all steps.
  Permuted MNIST is the same network on reordered pixels. Left out: dropout 0.1, the start values of
  `u` between 0 and `5^(1/784)` (close to that bound in the last layer), the limit
  `|u| ≤ 5^(1/784) ≈ 1.002` during training, and training itself.
- **Std ops:** `zeros`, `Linear`, `ReLU`, `Unsqueeze`, `BatchNorm`, `Softmax`.
- **Local layers:** `IndRNNLayer`: the std op `RNN` has a full recurrent matrix.
- **ONNX:** exports with `sinnd-onnx` (58 nodes, one `Scan` per layer). No weights were released.
  With random weights the probabilities agree within 3e-8 with a PyTorch transcription of the
  official cell and normalization, for 1, 17 and 784 steps.

## References

- **Paper:** Shuai Li, Wanqing Li, Chris Cook, Ce Zhu, Yanbo Gao, "Independently Recurrent Neural
  Network (IndRNN): Building A Longer and Deeper RNN", CVPR 2018. <https://arxiv.org/abs/1803.04831>
- **Code:** <https://github.com/Sunnydreamrain/IndRNN_pytorch> — the PyTorch cell, the CUDA kernel,
  and the sequential MNIST, Penn Treebank and NTU RGB+D scripts; the paper's original Theano and
  Lasagne code is <https://github.com/Sunnydreamrain/IndRNN_Theano_Lasagne>.
- **Reference implementation:** `pixelMNIST/Indrnn_plainnet.py` of the release; TensorFlow port
  <https://github.com/batzner/indrnn>, PyTorch port <https://github.com/StefOe/indrnn-pytorch>.
- **Further reading:** Shuai Li, Wanqing Li, Chris Cook, Yanbo Gao, "Deep Independently Recurrent
  Neural Network (IndRNN)", 2019. <https://arxiv.org/abs/1910.06251>
