# SiNND knowledge base

Model sheets of common neural network architecture families, each with a focused SiNND
description that passes `sinnd-check`. Every sheet follows the template and conventions of
[`doc/model-sheet.md`](../doc/model-sheet.md).

## Index

Sheets are listed by their primary field (front matter `field`), in order of publication.

<!-- One line per sheet: - [<Name>](<slug>.md) (<YYYY>): <one-line summary> -->

### fundamental

- [Hopfield network](hopfield-network.md) (1982): energy-based associative memory with attractor dynamics; modern form equals attention
- [Multilayer perceptron](multilayer-perceptron.md) (1986): stacked fully connected layers trained by backpropagation; learns hidden representations
- [Siamese network](siamese-network.md) (1993): twin networks with shared weights compared by a distance; verification and metric learning
- [Autoencoder](autoencoder.md) (2006): encoder and decoder around a narrow code, trained to reconstruct; nonlinear dimensionality reduction
- [Neural Turing Machine](neural-turing-machine.md) (2014): recurrent controller with differentiable content- and location-addressed external memory
- [End-to-end memory network](memory-network.md) (2015): multi-hop soft attention over embedded memories, trained from answers alone
- [Pointer Network](pointer-network.md) (2015): attention over the inputs used as the output distribution; outputs are input positions
- [Sparsely-gated mixture of experts](sparse-mixture-of-experts.md) (2017): noisy top-k gating over many feed-forward experts; capacity without compute
- [Deep Sets](deep-sets.md) (2017): shared element encoder, symmetric pooling and decoder; universal permutation-invariant functions
- [CapsNet](capsule-network.md) (2017): vector capsules connected by routing by agreement; pose-aware part-whole recognition
- [Neural ODE](neural-ode.md) (2018): hidden state integrated by an ODE solver with learned dynamics; continuous-depth networks
- [Liquid time-constant networks](liquid-time-constant.md) (2020): continuous-time neurons with input-dependent time constants; compact stable recurrent models
- [KAN](kolmogorov-arnold-network.md) (2024): learnable spline activations on edges, sums on nodes; interpretable MLP alternative

### vision/classification

- [LeNet-5](lenet.md) (1998): shared-weight convolutions and subsampling; the conv-pool-fc template of CNNs
- [AlexNet](alexnet.md) (2012): deep CNN with ReLU, dropout, LRN and two-GPU training; won ILSVRC-2012
- [Network in Network](network-in-network.md) (2013): mlpconv layers of 1x1 convolutions and global average pooling
- [VGG](vgg.md) (2014): deep stacks of 3x3 convolutions; simple, widely transferred features
- [GoogLeNet](inception.md) (2014): Inception modules of parallel 1x1, 3x3, 5x5 and pooling branches; Inception v1-v4
- [FaceNet](facenet.md) (2015): face images to unit-length embeddings trained with a triplet loss and semi-hard mining; Inception-ResNet-v1 re-implementation as reference, ArcFace as deviation
- [CRNN](crnn.md) (2015): CNN column features, bidirectional LSTMs and CTC for text line recognition without segmentation
- [ResNet](resnet.md) (2015): residual blocks with identity shortcuts; deep CNN baseline and backbone
- [SqueezeNet](squeezenet.md) (2016): Fire modules of 1x1 squeeze and 1x1/3x3 expand layers; AlexNet accuracy with 1.25M parameters
- [DenseNet](densenet.md) (2016): dense blocks in which every layer sees the concatenated maps of all earlier layers
- [Xception](xception.md) (2016): depthwise separable convolutions with residual connections; the extreme Inception
- [ResNeXt](resnext.md) (2016): ResNet bottlenecks with grouped 3x3 convolutions; cardinality as a new dimension
- [MobileNet](mobilenet.md) (2017): depthwise separable convolutions; V2 inverted residuals with linear bottlenecks for mobile devices
- [ShuffleNet](shufflenet.md) (2017): pointwise group convolutions with channel shuffle; V2 channel split from speed guidelines
- [Squeeze-and-Excitation Networks](senet.md) (2017): SE blocks recalibrate channels from global context; won ILSVRC-2017
- [EfficientNet](efficientnet.md) (2019): searched MBConv base network scaled in depth, width and resolution by one coefficient
- [RegNet](regnet.md) (2020): residual networks with quantized linear stage widths from design space design
- [Vision Transformer](vision-transformer.md) (2020): Transformer encoder over 16x16 image patches with a class token; wins with large-scale pre-training
- [DeiT](deit.md) (2020): ViT trained on ImageNet only with a strong recipe and a distillation token learning from a convnet teacher
- [RepVGG](repvgg.md) (2021): plain stack of 3x3 conv and ReLU at inference, trained with 1x1 and identity branches folded by re-parameterization
- [NFNet](nfnet.md) (2021): normalizer-free SE-ResNeXt with scaled weight standardization and adaptive gradient clipping
- [Pyramid Vision Transformer](pyramid-vision-transformer.md) (2021): four-stage transformer pyramid with spatial-reduction attention; v2 adds overlapping patches and conv FFN
- [Swin Transformer](swin-transformer.md) (2021): hierarchical transformer with shifted-window attention; linear cost, general vision backbone
- [MLP-Mixer](mlp-mixer.md) (2021): token-mixing and channel-mixing MLPs over image patches; no convolutions or attention
- [TrOCR](trocr.md) (2021): pre-trained image transformer encoder and text transformer decoder generating word pieces of a text line; greedy generation loop
- [MobileViT](mobilevit.md) (2021): MobileNetV2 blocks with unfold-transformer-fold blocks; light-weight global processing for mobile
- [ConvNeXt](convnext.md) (2022): ResNet modernized toward Swin: patchify stem, depthwise 7x7, inverted bottleneck, LayerNorm; pure ConvNet
- [MaxViT](maxvit.md) (2022): MBConv plus block and grid attention per block; local and global mixing at linear cost
- [FastViT](fastvit.md) (2023): reparameterized RepMixer conv stages and attention in the last stage; fast hybrid for mobile
- [Hiera](hiera.md) (2023): hierarchical ViT without extras: mask unit attention, max-pooled queries, MAE pre-training
- [Vision Mamba](vision-mamba.md) (2024): DeiT-like encoder of bidirectional Mamba blocks; linear in the number of patches

### vision/detection

- [Faster R-CNN](faster-r-cnn.md) (2015): region proposal network with anchors on shared features, RoI pooling and a Fast R-CNN head
- [YOLO](yolo.md) (2015): single-pass grid regression of boxes and classes; v3 with Darknet-53 and three scales
- [SSD](ssd.md) (2015): one-stage detector predicting default boxes of several scales and ratios from six feature maps
- [Feature Pyramid Network](fpn.md) (2016): top-down pathway with lateral connections; strong features at every scale, shared heads
- [RetinaNet](retinanet.md) (2017): dense one-stage detector on an FPN trained with focal loss; two-stage accuracy
- [FCOS](fcos.md) (2019): anchor-free per-pixel distances to the box sides on FPN levels, ranked by center-ness
- [CenterNet](centernet.md) (2019): objects as center-point heatmap peaks with size and offset; no anchors, no NMS
- [EfficientDet](efficientdet.md) (2019): EfficientNet backbone, weighted bi-directional feature pyramid (BiFPN) and compound scaling D0 to D7x
- [DETR](detr.md) (2020): transformer encoder-decoder with object queries and bipartite matching; detection as set prediction, no NMS
- [Deformable DETR](deformable-detr.md) (2020): multi-scale deformable attention to a few sampled points per level; 10x faster DETR training
- [OWL-ViT](owl-vit.md) (2022): CLIP ViT whose patch tokens predict boxes classified by text-query embeddings; open-vocabulary detection
- [Ultralytics YOLO](ultralytics-yolo.md) (2023): YOLOv8 to YOLO12; anchor-free decoupled head with distribution focal loss, `C2f` CSP blocks
- [Grounding DINO](grounding-dino.md) (2023): DINO-DETR fused with BERT in encoder, query selection and decoder; open-set detection from text prompts
- [RT-DETR](rt-detr.md) (2023): real-time DETR with a hybrid encoder (attention on the top level, convolutional fusion) and query selection; no NMS
- [YOLO-World](yolo-world.md) (2024): YOLOv8 with a CLIP text encoder, text-guided PAN and contrastive head; real-time open-vocabulary detection

### vision/segmentation

- [Fully Convolutional Network](fcn.md) (2014): convolutionalized classifier with in-network upsampling and skips; end-to-end per-pixel prediction
- [DeepLab](deeplab.md) (2014): atrous convolution, ASPP with image pooling and a light decoder; v3+ with aligned Xception
- [U-Net](u-net.md) (2015): symmetric encoder-decoder with concatenated skips; precise segmentation from few images
- [SegNet](segnet.md) (2015): VGG-16 encoder-decoder that upsamples with the max-pooling indices; memory-efficient
- [PSPNet](pspnet.md) (2016): dilated ResNet with a pyramid pooling module of global and sub-region context
- [Mask R-CNN](mask-r-cnn.md) (2017): Faster R-CNN with FPN, RoIAlign and a parallel per-class mask branch
- [HRNet](hrnet.md) (2019): parallel high-to-low resolution streams with repeated multi-resolution fusion
- [SegFormer](segformer.md) (2021): Mix Transformer encoder without positional encoding and an all-MLP decoder
- [Mask2Former](mask2former.md) (2021): universal mask classification with masked attention over multi-scale features
- [Segment Anything](segment-anything.md) (2023): promptable masks from points and boxes; ViT encoder trained on SA-1B

### vision/dense

- [FlowNet](flownet.md) (2015): end-to-end optical flow with siamese streams, a correlation layer and upconvolutional refinement
- [OpenPose](openpose.md) (2016): bottom-up multi-person pose with part confidence maps and part affinity fields, greedy limb matching
- [FlowNet 2.0](flownet-2.md) (2016): stacked FlowNets with warping, a small-displacement network and full-resolution fusion
- [RAFT](raft.md) (2020): all-pairs correlation pyramid and one weight-tied ConvGRU update operator iterated at 1/8 resolution
- [DPT](dpt.md) (2021): ViT encoder whose tokens are reassembled into multi-scale maps and fused by a RefineNet decoder; MiDaS v3.0 depth
- [ViTPose](vitpose.md) (2022): top-down pose with a plain MAE-pretrained ViT and a light deconvolution heatmap decoder
- [Depth Anything](depth-anything.md) (2024): DINOv2 encoder with a DPT decoder trained on 62M teacher-labeled images; V2 distills a synthetic-trained giant teacher

### vision/3d

- [PointNet](pointnet.md) (2016): shared per-point MLP and max pooling on raw point sets; PointNet++ stacks it on sampled, ball-grouped regions
- [PointPillars](pointpillars.md) (2018): LiDAR points encoded per vertical pillar and scattered into a BEV pseudo-image for a 2D detector; 62 Hz
- [NeRF](nerf.md) (2020): scene as an MLP from position and view direction to density and color, rendered by volume rendering with hierarchical sampling
- [Point Transformer](point-transformer.md) (2020): attention on point clouds; PTv3 serializes voxels along space-filling curves and attends in patches of 1024
- [BEVFormer](bevformer.md) (2022): BEV queries with spatial cross-attention into six cameras and temporal self-attention; camera-only 3D detection
- [DUSt3R](dust3r.md) (2023): two uncalibrated images to two pointmaps in one camera frame with a Siamese ViT and cross-attending decoders; MASt3R adds matching descriptors
- [VGGT](vggt.md) (2025): one feed-forward pass from many images to cameras, depth maps, point maps and point tracks with frame-wise and global alternating attention

### vision/video

- [I3D](i3d.md) (2017): Inception-v1 inflated to 3-D, bootstrapped from ImageNet weights, with RGB and optical-flow streams; introduced Kinetics
- [SlowFast](slowfast.md) (2018): a low-frame-rate Slow pathway for semantics and a lightweight high-frame-rate Fast pathway for motion, fused by lateral connections
- [TimeSformer](timesformer.md) (2021): convolution-free video ViT with divided space-time attention (temporal, then spatial, in every block); ViViT as deviation
- [VideoMAE](videomae.md) (2022): masked autoencoder pre-training of a plain video ViT with 90 % tube masking; data-efficient, no extra data

### vision/restoration

- [SRCNN](srcnn.md) (2014): first CNN for single-image super-resolution, three convolutions on the bicubic-upscaled luminance; VDSR and EDSR as deviations
- [ESRGAN](esrgan.md) (2018): GAN super-resolution with residual-in-residual dense blocks, a relativistic discriminator and a perceptual loss before activation; Real-ESRGAN (blind, U-Net discriminator) as reference
- [SwinIR](swinir.md) (2021): residual groups of shifted-window Swin Transformer layers at full resolution for super-resolution, denoising and JPEG artifact removal; real-world x4 as reference
- [Restormer](restormer.md) (2021): U-Net of transformer blocks with channel (transposed) attention and gated depthwise feed-forward networks; deblurring, deraining, denoising; NAFNet as deviation

### vision/self-supervised

- [DINO](dino.md) (2021): self-distillation of a momentum teacher with centering and sharpening; DINOv2/v3 frozen encoders
- [BEiT](beit.md) (2021): BERT-style masked image modeling that predicts dVAE visual tokens of masked patches
- [Masked Autoencoder](mae.md) (2021): ViT encoder on 25% visible patches and a light decoder reconstructing pixels
- [I-JEPA](jepa.md) (2023): predicts target-encoder representations of masked blocks from one context block; no augmentations
- [RADIO](radio.md) (2023): one ViT distilled from CLIP, DINOv2 and SAM teachers with per-teacher adaptors; any resolution

### generative/image

- [Variational autoencoder](vae.md) (2013): Gaussian latent posterior from an encoder, decoder trained by the evidence lower bound with reparametrization
- [Generative adversarial network](gan.md) (2014): generator from noise trained against a real-vs-fake discriminator in a minimax game
- [DCGAN](dcgan.md) (2015): all-convolutional GAN with transposed convolutions and batch normalization; WGAN critic
- [PixelCNN](pixelcnn.md) (2016): autoregressive image model with causal convolutions and exact likelihoods; PixelRNN, Gated PixelCNN, PixelCNN++
- [RealNVP](real-nvp.md) (2016): normalizing flow of invertible affine coupling layers with exact likelihood; Glow with actnorm and invertible 1x1 convolutions
- [Pix2Pix](pix2pix.md) (2016): conditional GAN for paired image-to-image translation with a U-Net generator and a PatchGAN discriminator
- [CycleGAN](cyclegan.md) (2017): unpaired image-to-image translation with two GANs tied by a cycle-consistency loss
- [VQ-VAE](vq-vae.md) (2017): autoencoder with a vector-quantized discrete latent space and a learned autoregressive prior; VQ-VAE-2 hierarchy
- [BigGAN](biggan.md) (2018): class-conditional GAN scaled to ImageNet with shared embeddings, hierarchical latents and the truncation trick
- [StyleGAN](stylegan.md) (2018): style-based generator with a mapping network, per-layer styles and noise; StyleGAN2 weight demodulation
- [DDPM](ddpm.md) (2020): diffusion model that reverses a fixed noising chain with a time-conditioned U-Net; FID 3.17 on CIFAR-10
- [VQGAN](vqgan.md) (2020): VQ autoencoder with perceptual and patch-adversarial losses and a transformer over the codes; sharp reconstructions at compression f=16
- [DALL·E](dall-e.md) (2021): caption and dVAE image tokens as one stream, modelled by a 64-layer sparse transformer; the released dVAE as image tokenizer
- [Latent diffusion](latent-diffusion.md) (2021): diffusion in the 8x smaller latent space of an autoencoder, conditioned through cross-attention; Stable Diffusion 1.5 from the prompt to the image
- [MaskGIT](maskgit.md) (2022): masked visual token modeling with a bidirectional transformer and confidence-ordered parallel decoding; Muse for text-to-image
- [Imagen](imagen.md) (2022): text-to-image in pixel space with a frozen T5-XXL encoder, a 64x64 base model and two Efficient U-Nets for super-resolution; dynamic thresholding
- [Diffusion Transformer](diffusion-transformer.md) (2022): latent diffusion denoised by a plain ViT with adaLN-Zero conditioning, where FID follows transformer compute; the base of PixArt, Stable Diffusion 3 and FLUX
- [ControlNet](controlnet.md) (2023): trainable copy of the locked Stable Diffusion encoder, connected by zero convolutions, for edges, depth, poses and layouts
- [Consistency models](consistency-model.md) (2023): network that maps any point of a diffusion trajectory to its image, for sampling in one or two steps
- [MMDiT](mmdit.md) (2024): Stable Diffusion 3's two-stream diffusion transformer with joint attention over image and text tokens, trained with rectified flow; the base of FLUX and SD3.5
- [Visual Autoregressive modeling](var.md) (2024): next-scale prediction over a pyramid of multi-scale VQ token maps, generated coarse to fine by an adaLN transformer; FID 1.73 on ImageNet 256x256 in ten passes
- [FLUX.1](flux.md) (2024): 12B rectified-flow transformer with 19 double-stream and 38 single-stream blocks, 3-axis RoPE, QK-norm and embedded guidance; base of FLUX Kontext, Fill and Krea

### generative/video

- [Stable Video Diffusion](stable-video-diffusion.md) (2023): temporal attention and convolutions in a latent diffusion U-Net; a video of 14 or 25 frames from an image
- [CogVideoX](cogvideox.md) (2024): joint text-video expert transformer over a 3-D causal VAE's latents; text-to-video at 720x480 with 3-D RoPE and full attention
- [Wan](wan.md) (2025): DiT denoising a 3-D causal VAE's latents with cross-attention text conditioning and one shared adaLN MLP with per-block biases; Wan2.2 adds a two-expert MoE over the denoising steps

### language

- [TextCNN](textcnn.md) (2014): one layer of convolutions over pre-trained word vectors with max-over-time pooling; strong sentence classification with little tuning
- [Bahdanau attention](bahdanau-attention.md) (2014): additive attention over bidirectional encoder annotations; neural machine translation without a fixed-size sentence vector
- [Sequence to sequence](seq2seq.md) (2014): a reversed source sentence read into one state vector that initializes a decoder LSTM; neural machine translation without attention
- [Bidirectional LSTM-CRF](bilstm-crf.md) (2015): bidirectional LSTM scores decoded by a linear-chain CRF; tags for parts of speech, chunks and entities
- [GNMT](gnmt.md) (2016): eight residual LSTM layers per side, one bidirectional bottom layer and a wordpiece vocabulary; attention computed at the bottom decoder layer and shared with the stack
- [ByteNet](bytenet.md) (2016): stacks of dilated convolutions, the decoder masked and placed on the encoder without attention; character-level translation in linear time
- [Quasi-Recurrent Neural Network](qrnn.md) (2016): masked convolutions over the time axis plus an elementwise pooling without weights that carries the state; a layer runs up to 16x faster than a cuDNN LSTM
- [ConvS2S](convs2s.md) (2017): convolutional blocks with GLU and an attention module in every decoder layer; no recurrence, 15 layers per side, position embeddings
- [Transformer](transformer.md) (2017): encoder-decoder of multi-head self-attention and position-wise feed-forward layers with sinusoidal positions and tied embeddings; no recurrence, fully parallel training, the base of BERT, GPT and T5
- [AWD-LSTM](awd-lstm.md) (2017): three-layer LSTM with DropConnect on the recurrent weights, variational and embedding dropout and tied word vectors; 57.3 perplexity on Penn Treebank, the pretrained encoder of ULMFiT
- [ELMo](elmo.md) (2018): character CNN and two-layer biLSTM language model whose three layers a task mixes with learned weights; contextual vectors for any token
- [GPT](gpt.md) (2018): decoder-only Transformer language model; GPT-1 is fine-tuned per task, GPT-2 performs tasks without training on them, GPT-3 learns them from examples in its input
- [Universal Transformer](universal-transformer.md) (2018): one self-attention block applied repeatedly over depth with tied weights and per-position halting; depth and computation set at run time
- [BERT](bert.md) (2018): bidirectional Transformer encoder pre-trained with a masked language model and next-sentence prediction, then fine-tuned per task; the base of the encoder families
- [Transformer-XL](transformer-xl.md) (2019): segment-level recurrence over cached hidden states plus relative position encodings; attention beyond a fixed-length context
- [Sparse Transformer](sparse-transformer.md) (2019): self-attention factorized into a local band and every-l-th column or block summaries, one pattern per block in a cycle, so a byte-level decoder models 3,072-byte images, 12K-token text and million-step audio at O(n√n) cost; 2.80 bits per byte on CIFAR-10
- [XLNet](xlnet.md) (2019): permutation language modeling with two-stream attention over a Transformer-XL backbone; no `[MASK]`, autoregressive and bidirectional
- [ALBERT](albert.md) (2019): BERT with a factorized embedding and one Transformer block shared by all layers; 12M parameters at BERT-base depth and width, sentence-order prediction
- [T5](t5.md) (2019): text-to-text encoder-decoder with log-bucketed relative position biases, RMSNorm and span-corruption pre-training; C4 and 11B parameters
- [BART](bart.md) (2019): denoising encoder-decoder that reconstructs text corrupted by any noising function (text infilling, sentence permutation); summarization and translation
- [Reformer](reformer.md) (2020): locality-sensitive hashing replaces dense attention, reversible layers drop the stored activations; a Transformer on 64K-token sequences with linear attention memory
- [ELECTRA](electra.md) (2020): discriminator-trained encoder that classifies every token as real or a sample of a small masked-LM generator; sample-efficient pre-training
- [Longformer](longformer.md) (2020): sliding-window attention plus global tokens; an encoder that reads 4096-token documents at RoBERTa-512 cost, with linear cost in the length
- [DeBERTa](deberta.md) (2020): two vectors per token, one for the content and one for the relative position, whose three products make the attention score; the absolute positions enter only in the decoding layer, and DeBERTaV3 trains the same encoder as an ELECTRA discriminator
- [Linformer](linformer.md) (2020): self-attention as a low-rank product — learned projections shrink the keys and values from n to k positions, so a layer costs O(n·k) and the model is linear in the length; RoBERTa-base quality at n = 512, k = 256
- [Linear Transformer](linear-transformer.md) (2020): kernel feature maps make attention linear in the length, causal masking a prefix sum and decoding a constant-state recurrence; Performer's FAVOR+ estimates the softmax kernel with positive orthogonal random features
- [Switch Transformer](switch-transformer.md) (2021): T5 with a router that sends each token to one of many feed-forward experts of limited capacity; up to 1.6T parameters at the computation of a dense model
- [FNet](fnet.md) (2021): the real part of a Fourier transform over text and channels replaces self-attention; an encoder without attention weights that trains 80% faster than BERT on GPUs at 92% of its GLUE score
- [Attention Free Transformer](attention-free-transformer.md) (2021): a mean of the values weighted by keys and learned position biases, then a gate from the query; no dot products and linear memory; AFT-local and AFT-conv prefer near places
- [GPT-NeoX](gpt-neox.md) (2021): GPT-J-6B, GPT-NeoX-20B and the Pythia models; attention and feed-forward network side by side, rotary positions on a quarter of the channels
- [PaLM](palm.md) (2022): parallel block without biases, SwiGLU and a single key and value head; 8B to 540B parameters, trained over two TPU pods
- [BLOOM](bloom.md) (2022): GPT-3-like decoder with ALiBi positions and normalized embeddings; 46 natural and 13 programming languages, 560M to 176B parameters, built in the open
- [Recurrent Memory Transformer](recurrent-memory-transformer.md) (2022): learned memory tokens at both ends of every segment, whose output is the memory of the next segment; close to Transformer-XL with far less memory
- [Mega](mega.md) (2022): a learned exponential moving average per channel in front of one gated attention head that reads chunks; linear cost in the length; 39M parameters for bytes, 252M for words
- [LLaMA](llama.md) (2023): RMSNorm, SwiGLU, rotary positions and no biases, the usual block of open language models; shared key and value heads since Llama 2, 1B to 405B parameters
- [MEGABYTE](megabyte.md) (2023): bytes in patches of fixed length; a large model over the patches and a small one that predicts the bytes of a patch
- [Falcon](falcon.md) (2023): parallel block with GELU and few key and value heads, trained mostly on filtered web text; 7B, 40B and 180B parameters
- [Phi](phi.md) (2023): small models trained on textbook-like and generated text; parallel block up to Phi-2, the Llama 2 block since Phi-3
- [LongNet](longnet.md) (2023): every head sees every r-th token of segments of growing length; linear cost, tested up to 32K tokens, runtime measured up to 1B
- [Qwen](qwen.md) (2023): LLaMA block with biases for queries, keys and values and a vocabulary for many languages; Qwen to Qwen2.5 with 0.5B to 72B parameters
- [Mistral 7B](mistral.md) (2023): LLaMA block with sliding window attention over 4,096 tokens and a rolling buffer of constant size for keys and values
- [Mixtral 8x7B](mixtral.md) (2023): Mistral block with two of eight SwiGLU experts per token and attention over the whole context; 46.7B parameters, 12.9B active
- [OLMo](olmo.md) (2024): fully open models with data, code and checkpoints; normalized outputs and QK-norm since OLMo 2, sliding window in Olmo 3; 1B to 32B parameters
- [Gemma](gemma.md) (2024): GeGLU, layers with an attention window between global ones, normalized outputs, limited scores (Gemma 2) or QK-norm (Gemma 3); 268M to 27B parameters
- [Jamba](jamba.md) (2024): hybrid decoder of seven Mamba layers and one attention layer per block, MoE in every other layer and no positional encoding; 52B total / 12B active at 256K context
- [Infini-attention](infini-attention.md) (2024): attention within segments and, with the same queries, keys and values, a matrix memory of all earlier segments; one gate per head mixes both
- [Differential Transformer](differential-transformer.md) (2024): the difference of two attention maps per head cancels attention to irrelevant tokens; the loss of a Transformer with about 65% of its parameters
- [Byte Latent Transformer](byte-latent-transformer.md) (2024): bytes instead of tokens; small models group them into patches whose length follows the entropy of the next byte, a large Transformer works on the patches
- [DeepSeek-V3](deepseek-v3.md) (2024): multi-head latent attention, 8 of 256 small experts per token plus a shared one, balancing biases, prediction of a second token; 671B parameters, 37B active; base of DeepSeek-R1
- [MiniMax-01](minimax-01.md) (2025): seven layers with linear (lightning) attention for each one with softmax attention, 2 of 32 experts per token; 456B parameters, 45.9B active, trained with one million tokens of context
- [LLaDA](llada.md) (2025): masked diffusion with a Transformer without causal mask; starts with an answer of masks and keeps the most certain tokens in every step; 8B parameters
- [Native Sparse Attention](native-sparse-attention.md) (2025): attention to joined pieces, selected blocks and recent tokens, trained from the start; 27B parameters; MoBA and DeepSeek Sparse Attention as variants
- [Forgetting Transformer](forgetting-transformer.md) (2025): a forget gate per head and token in softmax attention replaces positions; 760M parameters, better on long texts than a Transformer with rotary positions
- [Nemotron-H](nemotron-h.md) (2025): 4B to 56B hybrids of Mamba-2 layers with one grouped-query attention layer per eleven and squared-ReLU feed-forwards, no positional encoding at all; Nemotron 3 turns the feed-forwards into mixtures of experts at up to a million tokens
- [Llama 4](llama-4.md) (2025): mixture of experts with text and images in one decoder; every fourth layer has no positions and sees the whole text; 109B and 402B parameters, 17B active
- [Qwen3](qwen3.md) (2025): QK-norm instead of biases, reasoning on demand; dense models with 0.6B to 32B parameters and sparse ones with 8 of 128 experts, 30B and 235B
- [Gemma 3n](gemma-3n.md) (2025): language, image and sound models for small devices; token vectors per layer, nested sizes, four residual streams (AltUp), shared keys and values; 5.4B and 7.9B parameters
- [GLM-4.5](glm-4-5.md) (2025): experts as in DeepSeek-V3 in more and narrower blocks, 96 query heads, rotary positions in half of a head; 353B parameters, 32B active
- [gpt-oss](gpt-oss.md) (2025): 4 of 32 or 128 experts per token, learned attention sinks, window of 128 tokens in every other layer; 21B and 117B parameters
- [Qwen3-Next](qwen3-next.md) (2025): three Gated DeltaNet layers per layer of gated attention, 10 of 512 experts per token; 80B parameters, 3B active; the layout of Qwen3.5 with dense and sparse models
- [Kimi Linear](kimi-linear.md) (2025): Kimi Delta Attention, a delta rule with one decay per key channel, in three of four layers and latent attention without positions in the fourth; 48B parameters, 3B active
- [Arcee Trinity](arcee-trinity.md) (2025): 4 of 256 experts per token, gated attention, three layers with a window for each global one without positions; 6B, 26B and 399B parameters
- [Gemma 4](gemma-4.md) (2026): keys also serve as values in global layers, only a quarter of the channels is rotated there; sizes for phones with token vectors per layer, one with 128 experts; 5B to 31B parameters
- [DeepSeek-V4](deepseek-v4.md) (2026): tokens joined in groups of 4 or 128 to one entry of the cache, an index network that selects entries, four residual streams mixed by constrained matrices; 284B and 1.6T parameters, 13B and 49B active, a million tokens of context
- [Kimi K3](kimi-k3.md) (2026): the hybrid of Kimi Linear with 2.8T parameters, 104B active; attention over the outputs of earlier layers instead of a residual stream, 16 of 896 experts on half of the channels, bounded decays and activations

### language/embedding

- [word2vec](word2vec.md) (2013): log-linear CBOW and skip-gram trained on billions of unlabelled words; released Google News vectors with linear analogy structure
- [Sentence-BERT](sentence-bert.md) (2019): siamese BERT encoder with masked mean pooling and an NLI classification objective; one sentence to one embedding compared by cosine similarity, 10,000 sentences in seconds instead of 65 hours, the bi-encoder of the sentence-transformers library
- [ColBERT](colbert.md) (2020): per-token BERT embeddings scored by late interaction, the sum of maximum cosine similarities per query token; passages encoded offline, over 170x faster than a BERT cross-encoder, ColBERTv2 compresses the index 6-10x

### sequence

- [Simple recurrent network](elman-rnn.md) (1990): hidden layer fed back through context units; the vanilla RNN
- [Long short-term memory](lstm.md) (1997): gated memory cells with a constant error carousel; long-range recurrent model
- [Echo state network](echo-state-network.md) (2001): random recurrent layer left untrained, only a linear readout is fitted by regression; reservoir computing
- [Clockwork RNN](clockwork-rnn.md) (2014): hidden layer split into modules that update with different periods and keep their state in between; long lags with fewer weights than an RNN
- [Gated recurrent unit](gru.md) (2014): reset and update gates without a separate cell; a lighter LSTM
- [Convolutional LSTM Network](convlstm.md) (2015): LSTM gates computed by convolutions, so states are maps; an encoding and a forecasting stack predict the next frames of radar maps and videos
- [Unitary Evolution RNN](unitary-rnn.md) (2015): complex recurrent matrix composed of phases, reflections, a permutation and Fourier transforms; unitary with O(n) parameters, so gradients cannot explode
- [Simple Recurrent Unit](sru.md) (2017): gates see the state only channel by channel, and a highway passes the input; 5-9x faster than a cuDNN LSTM
- [Temporal Convolutional Network](tcn.md) (2018): residual blocks of dilated causal convolutions; better than LSTM and GRU of the same size on most classic tasks for recurrent networks
- [IndRNN](indrnn.md) (2018): one recurrent weight per neuron instead of a matrix; trains with ReLU on 5,000 steps and in stacks of 21 layers
- [Legendre Memory Unit](legendre-memory-unit.md) (2019): a fixed linear memory holds a sliding window of the input as Legendre coefficients, read by a small tanh layer; the predecessor of HiPPO and S4
- [S4](s4.md) (2021): one state space model with a diagonal-plus-low-rank HiPPO matrix per feature, computed as a long FFT convolution in training and as a recurrence in generation; 86.09% average on the Long Range Arena
- [H3](h3.md) (2022): two state space models and two products in place of attention, `Q · diagonal(shift(K) ⊗ V)`; within 0.4 perplexity of a Transformer, and better with two attention layers left in
- [Hyena](hyena.md) (2023): long convolutions, whose filters a small network computes, alternating with elementwise products; matches GPT at 153M parameters and recalls over 131k tokens
- [Linear Recurrent Unit](linear-recurrent-unit.md) (2023): complex diagonal linear recurrence with stable exponential parameters and normalized inputs; close to S4 on the Long Range Arena without its continuous-time theory
- [RWKV](rwkv.md) (2023): attention-free recurrent language models that train in parallel; fading averages per channel in RWKV-4, a matrix per head with a generalized delta rule in RWKV-7
- [RetNet](retnet.md) (2023): linear attention with a fixed exponential decay per head, computed in parallel for training and as a recurrence with a constant state for generation
- [HGRN](hgrn.md) (2023): linear recurrence whose forget gates have learned lower bounds that grow from layer to layer; HGRN2 expands the state to a matrix per head
- [Mamba](mamba.md) (2023): state space model whose step size and matrices depend on the token, in one gated block without attention or MLP; Mamba-2 with one decay per head
- [Gated Linear Attention](gated-linear-attention.md) (2023): linear attention whose state fades by a gate per key channel that depends on the token, with a fast chunkwise training algorithm; matches a Transformer at 1.3B
- [Based](based.md) (2024): hybrid of linear attention with second-order Taylor features, attention in small windows and gated convolutions; better recall than Mamba with a constant state
- [Griffin](griffin.md) (2024): hybrid of RG-LRU recurrent blocks and local sliding-window attention; Hawk is the all-recurrent variant, RecurrentGemma the open 2B and 9B decoder family with a fixed-size decoding state
- [xLSTM](xlstm.md) (2024): LSTM with exponential gates and a matrix memory that trains in parallel (mLSTM) or a scalar memory with recurrent gates (sLSTM); released with 7B parameters
- [TTT layers](ttt.md) (2024): Test-Time Training makes the recurrent state a small model updated by self-supervised gradient descent at test time; TTT-Linear and TTT-MLP are linear-time decoders whose per-head linear or MLP state keeps improving perplexity through 32k context
- [Minimal RNN](min-rnn.md) (2024): LSTM and GRU whose gates depend on the input alone, without tanh; trained by a parallel scan with 13-38% of the parameters
- [Hymba](hymba.md) (2024): attention heads and a Mamba head in parallel in every block with learned meta tokens, three global attention layers, sliding windows and cross-layer KV sharing; Hymba-1.5B-Base beats SmolLM2-1.7B and Llama-3.2-3B on the paper's seven-task average with a 79 MB 8K FP16 cache
- [Gated DeltaNet](gated-deltanet.md) (2024): linear attention that fades like Mamba-2 and replaces the value stored for a key (delta rule); used in Qwen3-Next and Olmo Hybrid
- [Titans](titans.md) (2024): neural long-term memory whose MLP weights are updated at test time by gradient descent with momentum and adaptive weight decay; MAC attaches the retrieved memory and persistent tokens to segmented attention, and beats Transformer++ and Mamba at 340M to 760M parameters
- [Log-Linear Attention](log-linear-attention.md) (2025): linear attention with one state per bucket of tokens, whose sizes double with the distance; applied to Mamba-2 and Gated DeltaNet
- [Mamba-3](mamba-3.md) (2026): Mamba-2 with a more accurate discretization, a complex state written as a rotation of `B` and `C`, and several inputs and outputs per state; solves parity

### speech

- [RNN Transducer](rnn-transducer.md) (2012): a transcription network and a prediction network feed a joint network over an input-output lattice; forward-backward sums all alignments for sequences of any length
- [Listen, Attend and Spell](listen-attend-spell.md) (2015): pyramidal BLSTM listener (8x time reduction) and content-attention two-layer LSTM speller over characters; 14.1% clean / 16.5% noisy WER on Google voice search, 10.3% / 12.0% with LM rescoring
- [Deep Speech 2](deepspeech.md) (2015): 2D time-frequency convolutions, sequence-wise BatchNorm and stacked bidirectional clipped-ReLU RNNs trained end to end with CTC; 45.0M LibriSpeech model, 6.85% test-clean WER
- [WaveNet](wavenet.md) (2016): autoregressive raw-audio model of causal dilated convolutions with gated activations, residual and skip connections and a 256-way μ-law softmax, also as a vocoder for mel spectrograms; TTS MOS above 4.0
- [Tacotron 2](tacotron.md) (2017): recurrent character-to-mel spectrogram encoder-decoder with location-sensitive attention, stop token and post-net, followed by a modified WaveNet vocoder; MOS 4.53 close to natural speech
- [Conv-TasNet](conv-tasnet.md) (2018): learned time-domain encoder and transposed-convolution decoder with a dilated depthwise convolutional mask generator; surpasses ideal time-frequency magnitude masks on WSJ0-2mix with 5.1M parameters; the causal version needs 0.4 ms for a frame of 2 ms on a CPU
- [ECAPA-TDNN](ecapa-tdnn.md) (2020): convolutions over time with squeeze-and-excitation and Res2Net blocks and an attention pooling per channel turn a recording into one vector per speaker; 0.87% EER on VoxCeleb1
- [Conformer](conformer.md) (2020): Transformer encoder with a depthwise convolution after the attention between two half-step feed-forward modules; 2.1% / 4.3% WER on LibriSpeech test-clean / test-other without a language model
- [FastSpeech 2](fastspeech.md) (2020): Transformer with convolutions that makes all frames of the mel spectrogram at once from phonemes and predicted durations, pitch and energy; no teacher model; 3.83 MOS on LJSpeech, 47.8x faster than an autoregressive Transformer
- [wav2vec 2.0](wav2vec-2.md) (2020): convolutions over the waveform and a Transformer, pre-trained without labels to tell the quantized features of hidden frames from others, fine-tuned with CTC; 1.8% / 3.3% WER on LibriSpeech with a language model
- [HiFi-GAN](hifi-gan.md) (2020): GAN vocoder with residual blocks of several widths side by side, trained against discriminators that look at every 2nd, 3rd, 5th, 7th and 11th sample; 4.36 MOS (recordings 4.45), 167.9x faster than real time on a V100
- [VITS](vits.md) (2021): from phonemes to the waveform in one model: variational autoencoder with a flow between text and speech, random durations and the generator of HiFi-GAN; 4.43 MOS (recordings 4.46); also converts voices
- [HuBERT](hubert.md) (2021): the network of wav2vec 2.0, pre-trained to predict the clusters of hidden frames, which come from k-means on features of the model before; 1.8% / 2.9% WER on LibriSpeech with a language model
- [Whisper](whisper.md) (2022): encoder-decoder Transformer trained on 680,000 hours from the internet; tokens select transcription in 99 languages, translation into English and timestamps; 12.8% average WER on 13 English test sets without fine-tuning
- [VALL-E](vall-e.md) (2023): text to speech as a language model over EnCodec indices: one Transformer writes the first codebook, a second one the other seven at once; speaks in the voice of a recording of 3 seconds; 5.9% WER on LibriSpeech (YourTTS 7.7%)
- [Fast Conformer](fast-conformer.md) (2023): Conformer with 8x depthwise separable subsampling and smaller kernels, 2.8x faster; encoder of Parakeet and Canary
- [StyleTTS 2](styletts-2.md) (2023): phonemes to sound in one pass; diffusion draws only one vector per sentence, the style, and WavLM serves as a discriminator; rated above the recordings of LJ Speech (+0.28 in direct comparison), also copies voices
- [CosyVoice](cosyvoice.md) (2024): Qwen2.5-0.5B writes 25 speech tokens per second, flow matching gives them the voice of a recording; for whole sentences and streaming; 1.45% / 2.57% errors on the Chinese / English SEED tests; also converts voices
- [Moshi](moshi.md) (2024): spoken dialogue in two parallel streams: a 7B language model reads the tokens of the user and writes its own text and sound every 80 ms; with the streaming codec Mimi (1.1 kbps); about 200 ms latency
- [F5-TTS](f5-tts.md) (2024): Diffusion Transformer with flow matching from noise, a recording and filled-up characters to a mel spectrogram, without phonemes or durations; sway sampling; 2.42% WER on LibriSpeech-PC in a voice from a recording

### audio

- [Demucs](demucs.md) (2019): waveform U-Net with GLU and a bidirectional LSTM bottleneck, later hybrid time/spectral bi-U-Nets and a cross-domain Transformer; 4.81 dB SDR without extra data and 9.20 dB with extra data, sparse attention and per-source fine-tuning
- [Audio Spectrogram Transformer](audio-spectrogram-transformer.md) (2021): DeiT on overlapping patches of a log-mel spectrogram, started from ImageNet weights; 0.459 mAP on AudioSet (0.485 as an ensemble), 98.1% on Speech Commands V2
- [EnCodec](encodec.md) (2022): neural audio codec of convolutions, an LSTM and residual vector quantization; 1.5 to 24 kbps with one model of 19.0M parameters, at 3 kbps better than Opus at 12 kbps; source of audio tokens for language models
- [MusicGen](musicgen.md) (2023): one Transformer writes the four codebooks of EnCodec with a delay of one step between them, from a T5-encoded description to music at 32 kHz; 420M to 3.3B parameters

### multimodal

- [LayoutLM](layoutlm.md) (2019): BERT that also reads where the words stand on a page; later versions add the image of the page; labels forms, 78.66 F1 on FUNSD, version 3 90.29
- [CLIP](clip.md) (2021): an image and a text encoder learn from 400 million pairs which text belongs to which image; classifiers are written as sentences; 76.2% on ImageNet without training on it
- [Perceiver](perceiver.md) (2021): a few hundred latents read inputs of any kind by cross-attention, a Transformer works on them, and in Perceiver IO queries read any outputs; 78.0% / 79.0% on ImageNet from single pixels, GLUE from bytes as good as BERT
- [Donut](donut.md) (2021): reads page images without OCR: a Swin Transformer and four layers of BART write the wanted fields as text that converts to JSON; 95.30% on RVL-CDIP
- [Flamingo](flamingo.md) (2022): gated cross-attention between the blocks of a frozen language model reads images and videos; learns tasks from a few examples in the prompt; 113.8 CIDEr on COCO captions with 32
- [CLAP](clap.md) (2022): CLIP for sounds: CNN14 and BERT learn from 128,010 recordings with descriptions; 82.6% on ESC-50 without training on it
- [BLIP-2](blip-2.md) (2023): a small Transformer condenses an image into 32 vectors for a frozen language model; 65.0% on VQAv2 without training on it, with 188M trained parameters
- [LLaVA](llava.md) (2023): two linear layers turn image patches into tokens for a chat model, trained on conversations that GPT-4 wrote from captions; LLaVA-1.5 13B 80.0% on VQAv2
- [ImageBind](imagebind.md) (2023): six encoders for images, texts, sounds, depth, heat and motion share one space, each trained only with images; 66.9% on ESC-50 by texts, without a sound-text pair in the training
- [Qwen-VL](qwen-vl.md) (2023): images and videos of any size for the Qwen language models, with rotary positions for time, row and column; gives boxes and reads documents; Qwen2.5-VL 7B 95.7% on DocVQA and 58.6% on MMMU
- [Florence-2](florence-2.md) (2023): one encoder-decoder of 232M or 777M parameters writes captions, boxes and outlines as text, with coordinates as tokens; trained on 5 billion annotations; 135.6 CIDEr on COCO captions and 37.5% AP without fine-tuning
- [Chameleon](chameleon.md) (2024): one language model trained from scratch on text and image tokens in any order; normalized queries and keys keep the training stable; 34B: 120.2 CIDEr on COCO captions with 2 examples
- [Transfusion](transfusion.md) (2024): one LLaMA-like Transformer predicts words and removes noise from image patches, which see each other in both directions; needs 1/34 of the compute of discrete image tokens for the same FID; 0.63 on GenEval
- [Janus](janus.md) (2024): one language model reads images with SigLIP and draws them as codes of a VQGAN, with separate encoders for both tasks; Janus-Pro-7B 79.2 on MMBench and 0.80 on GenEval

### graph

- [Gated Graph Neural Network](gated-graph-neural-network.md) (2015): states of the nodes updated a fixed number of times by a GRU that reads the neighbors, with weights per type of link; writes sequences as GGS-NN; 271 weights solve bAbI task 4 from 50 examples
- [Graph Convolutional Network](gcn.md) (2016): a linear map and a mean over the neighbors weighted by the degrees; two layers with 23,040 weights label the papers of Cora from 20 examples per class; 81.5%
- [Relational Graph Convolutional Network](r-gcn.md) (2017): graph convolution with a matrix for every type and direction of a link, built from shared or block-diagonal parts; classifies entities and finds missing facts; 0.248 filtered MRR on FB15k-237
- [Message Passing Neural Network](mpnn.md) (2017): message, update and readout as the common scheme of graph networks; matrices computed from bond and distance and a Set2Set readout predict 11 of 13 properties of QM9 within chemical accuracy
- [GraphSAGE](graphsage.md) (2017): reads a random sample of the neighbors by mean, LSTM or maximum and keeps the node apart from them, so it works on graphs not seen in training; 0.954 F1 on Reddit; as PinSAGE on 3 billion nodes
- [Graph Attention Network](gat.md) (2017): nodes weight their neighbors by attention with several heads; 83.0% on Cora and 0.973 F1 on PPI; GATv2 lets the ranking of the neighbors depend on the node
- [Graph Isomorphism Network](gin.md) (2018): the sum over the neighbors and an MLP, provably as strong as the Weisfeiler-Lehman test, with readouts of all layers for whole graphs; 89.4% on MUTAG, 92.4% on REDDIT-BINARY
- [Temporal Graph Networks](temporal-graph-network.md) (2020): a memory for every node, updated by a GRU with each event of a stream, and attention over the last 10 neighbors; predicts links of Wikipedia with 98.5% average precision
- [E(n) Equivariant Graph Neural Network](egnn.md) (2021): messages from distances move the nodes along their differences, so results turn with the input; predicts moving particles, properties of molecules and the links of graphs
- [Graphormer](graphormer.md) (2021): a plain Transformer over all nodes whose attention scores get learned numbers for the length and the bonds of the shortest path; 0.0865 eV mean error for the HOMO-LUMO gap on PCQM4Mv2

### reinforcement-learning

- [Deep Q-network](dqn.md) (2013): three convolutions estimate the value of every action from the screen, trained with replay and a target network; with Dueling DQN and Rainbow
- [AlphaGo and AlphaZero](alphazero.md) (2016): networks that suggest moves and judge positions guide a tree search; AlphaZero learns Go, chess and shogi by playing against itself
- [Asynchronous Advantage Actor-Critic](a3c.md) (2016): policy and value from one small network, trained by many parallel games without a replay memory; with LSTM and for continuous control
- [IMPALA](impala.md) (2018): many actors play, one learner trains, and V-trace corrects for their outdated policies; its small residual network is a common choice for pixels
- [World Models](world-models.md) (2018): a VAE and an LSTM learn to see and to predict without reward; a controller with 867 weights acts on them, trained even in the dream of the model
- [AlphaStar](alphastar.md) (2019): plays StarCraft II; a transformer over units, scatter connections into the map and an LSTM, then an order drawn part by part with a pointer network; Grandmaster through league training
- [MuZero](muzero.md) (2019): tree search in a learned model that predicts only reward, value and policy; plays board games and Atari without knowing the rules
- [Dreamer](dreamer.md) (2019): learns a recurrent model of its world and trains its policy on imagined sequences; the third version solves over 150 tasks with one setting
- [Decision Transformer](decision-transformer.md) (2021): a small GPT that continues a sequence of wanted returns, states and actions; reinforcement learning from recorded data without a value function
- [Gato](gato.md) (2022): one transformer that plays, controls robots, describes images and chats; everything is a row of tokens; 604 tasks with one set of weights, 1.18B parameters

### robotics

- [Diffusion Policy](diffusion-policy.md) (2023): draws a short plan of robot actions out of noise, conditioned on camera images; copes with several equally good solutions; U-Net or transformer, with DDPM and DDIM
- [ACT](act.md) (2023): predicts the next 100 joint positions of two robot arms in one pass with a DETR-like transformer; learns fine work from 50 demonstrations; with temporal ensembling and the style encoder of training
- [OpenVLA](openvla.md) (2024): Llama 2 with DINOv2 and SigLIP that answers an image and an instruction with seven tokens, read as a movement of the robot; open weights, 7.5B parameters
- [π0](pi0.md) (2024): PaliGemma reads images and instruction once, a small action expert turns noise into 50 steps by flow matching; one model for many robots; with π0.5

### recommendation

- [Wide & Deep](wide-and-deep.md) (2016): a linear model with crossed features and a deep network with embeddings, trained as one; memorizes and generalizes
- [Two-tower retrieval](two-tower.md) (2016): a vector for the user and one per item, compared by dot product; finds candidates among millions (YouTube)
- [DeepFM](deepfm.md) (2017): a factorization machine and a deep network on shared embeddings; predicts clicks without crossed features made by hand
- [Neural Collaborative Filtering](neural-collaborative-filtering.md) (2017): a small network instead of the dot product between user and item vectors; GMF, MLP and NeuMF
- [Deep Interest Network](deep-interest-network.md) (2017): weighs the history of a user by the ad in question; DIEN adds GRUs that follow interests over time
- [Deep & Cross Network](deep-cross-network.md) (2017): cross layers that multiply features to a set degree, next to a deep network; DCN-V2 with whole or low-rank matrices
- [Multi-gate Mixture-of-Experts](mmoe.md) (2018): shared experts with one gate per task, for several goals at once; PLE adds experts per task
- [SASRec](sasrec.md) (2018): a small Transformer over the items a user has taken, which predicts the next one; BERT4Rec looks in both directions
- [DLRM](dlrm.md) (2019): dot products between embeddings and a dense vector, then a second network; the benchmark for recommendation systems
- [HSTU](hstu.md) (2024): attention without softmax over a user's actions and their times; Meta's generative recommenders, which grow with computing power

### tabular

- [TabNet](tabnet.md) (2019): picks a few columns per row in several steps with sparse attention, so the choice can be read; can learn from rows without labels
- [FT-Transformer](ft-transformer.md) (2021): a token for every column and a Transformer over the row; with TabTransformer and a strong ResNet baseline for tables
- [TabPFN](tabpfn.md) (2022): reads known and new rows of a small table together and answers in one pass, learned from millions of artificial tables; v2 with a token per cell and regression

### time-series

- [LSTNet](lstnet.md) (2017): convolution, a GRU, a second GRU that jumps from day to day and a linear bypass forecast many series at once
- [DeepAR](deepar.md) (2017): one LSTM for all series predicts a distribution per step and draws possible futures from it; normal or negative binomial, scaled per series
- [DCRNN](dcrnn.md) (2017): traffic at all sensors of a road network; GRU cells whose matrix products spread values along the roads, with the traffic and against it
- [STGCN](stgcn.md) (2017): traffic forecasts by convolutions alone, along time and along the roads; far faster to train than recurrent graph networks
- [MQ-RNN](mq-rnn.md) (2017): quantiles of all future steps at once, trained from every point of a series in one pass; MQ-CNN with dilated convolutions
- [ES-RNN](es-rnn.md) (2018): exponential smoothing with learned numbers per series, joined with a dilated LSTM for all series; winner of the M4 competition
- [Deep State Space Models](deep-state-space.md) (2018): an LSTM sets the parameters of a linear state space model per series; exact likelihood and forecast by a Kalman filter
- [N-BEATS](n-beats.md) (2019): fully connected blocks that each explain a part of the past and add to the forecast; readable trend and season; N-HiTS for long horizons
- [Graph WaveNet](graph-wavenet.md) (2019): gated convolutions over time and graph convolutions over roads and learned links, a whole hour of traffic at once; with MTGNN, which needs no given graph
- [OmniAnomaly](omnianomaly.md) (2019): finds anomalies in dozens of metrics of a machine; a recurrent autoencoder with random hidden states judges how probable the newest values are
- [InceptionTime](inceptiontime.md) (2019): gives a class to a whole time series; five convolutional networks with filters of 10, 20 and 40 steps side by side vote
- [Temporal Fusion Transformer](temporal-fusion-transformer.md) (2019): facts, past and known future in one network with LSTMs and attention; quantiles, and weights that show which variables and hours counted
- [Informer](informer.md) (2020): a Transformer for long horizons — only the most telling queries attend to all steps, the encoder halves the sequence between layers, the decoder writes the whole future at once
- [TimeGrad](timegrad.md) (2021): an LSTM remembers the past, a diffusion model draws the next values of all series together
- [SCINet](scinet.md) (2021): splits a series again and again into even and odd steps, with convolutions that let both halves exchange what they find
- [Autoformer](autoformer.md) (2021): splits season and trend in every layer and replaces attention by the autocorrelation of the series, which finds its periods and adds stretches one period apart
- [CSDI](csdi.md) (2021): a diffusion model draws missing values given the known ones, with attention along time and between variables; also forecasts
- [Pyraformer](pyraformer.md) (2021): attention along a pyramid of coarser and coarser steps, each node sees only neighbors, parent and children; long horizons or the distribution of the next value
- [Anomaly Transformer](anomaly-transformer.md) (2021): finds faults without labels — a step whose attention hardly differs from a bell curve around it, and that is rebuilt badly, is suspicious
- [NeuralProphet](neuralprophet.md) (2021): forecast as a sum of readable parts, trend, seasons, events and, new against Prophet, the last values
- [FEDformer](fedformer.md) (2022): the frame of Autoformer with weights and attention between a random choice of frequencies, or on several scales of a wavelet transform
- [SAITS](saits.md) (2022): fills gaps in time series; two blocks of attention in which no step attends to itself, and a learned weight between their estimates
- [DLinear](dlinear.md) (2022): one linear layer over time for the trend and one for the rest; the tiny baseline that beat the Transformers for long horizons; with NLinear
- [Crossformer](crossformer.md) (2022): segments of each variable as tokens; attention along time, then between the variables through a few learned routers; one forecast per scale
- [TimesNet](timesnet.md) (2022): writes a series in rows of its strongest periods and runs convolutions for images over them; forecasts, gaps, anomalies and classes with one backbone
- [PatchTST](patchtst.md) (2022): pieces of 16 steps as tokens of a plain Transformer, each variable on its own; also learns without a task by restoring hidden pieces
- [TSMixer](tsmixer.md) (2023): fully connected layers in turn over the steps and over the variables; an extended version reads known future and traits; with Tiny Time Mixers, pre-trained with 0.8M weights
- [TiDE](tide.md) (2023): dense residual blocks read the past of a series with all known facts about past and future steps, next to a linear layer; as good as PatchTST and faster
- [Time-LLM](time-llm.md) (2023): a frozen language model forecasts; pieces of a series become mixtures of word vectors, and a text with facts about the series stands in front
- [iTransformer](itransformer.md) (2023): the whole past of a variable is one token, so attention works between the variables; with TimeXer, which forecasts one series with the help of others
- [Lag-Llama](lag-llama.md) (2023): small pre-trained decoder whose tokens hold values from 84 earlier times; draws futures from a Student's t distribution, for any rhythm and horizon
- [TimesFM](timesfm.md) (2023): pre-trained decoder over patches of 32 steps that forecasts 128 steps at once without training on the target; with version 2.5
- [Timer](timer.md) (2024): pre-trained decoder that forecasts the next 96 steps like GPT the next word; the same principle fills gaps and finds anomalies
- [Moirai](moirai.md) (2024): pre-trained encoder that fills hidden patches of any number of variables with a mixture of four distributions; with Moirai-MoE and Moirai 2.0
- [MOMENT](moment.md) (2024): T5 encoder pre-trained by restoring hidden patches; fills gaps, finds anomalies, gives vectors for classes, forecasts with one new layer
- [Chronos](chronos.md) (2024): rounds values to 4,093 levels and lets a T5 continue them like words; with Chronos-Bolt (patches, quantiles) and Chronos-2 (related series, covariates)
- [SOFTS](softs.md) (2024): many series exchange information over one common vector in place of attention between pairs, so the cost grows only linearly with their number
- [TimeMixer](timemixer.md) (2024): the past at several resolutions; seasons are passed from fine to coarse, trends from coarse to fine, and every scale adds a forecast; linear layers alone
- [Time-MoE](time-moe.md) (2024): pre-trained decoder with one token per value; two of eight experts and a shared one per layer, output layers for 1, 8, 32 and 64 steps
- [Sundial](sundial.md) (2025): pre-trained decoder whose state guides a small flow network, which turns noise into possible futures of 720 steps
- [Toto](toto.md) (2025): pre-trained decoder for the measurements of computer systems; eleven layers over time, one over variables, a mixture of 24 distributions; with version 2.0 (whole horizon at once, quantiles)
- [EXFormer](exformer.md) (2025): exchange rates of the next day from 28 variables weighed anew each day, with attention on trends at three scales; no better than a forecast of no change

### science

- [SchNet](schnet.md) (2017): energies of molecules and crystals by convolutions whose filters a small network computes from the distance, smooth enough to derive forces; 0.31 kcal/mol on QM9
- [Physics-informed neural networks](pinn.md) (2017): feed-forward tanh network on space-time coordinates trained with a PDE residual from automatic differentiation at collocation points; forward solutions and inverse discovery of PDE coefficients, 3,021 parameters for Burgers' equation with 6.7e-4 relative L2 error
- [DeepONet](deeponet.md) (2019): branch network over input-function samples and trunk network over query locations whose dot product learns explicit and implicit operators; unstacked form with bias, 7,401 parameters for the antiderivative example
- [Fourier neural operator](fourier-neural-operator.md) (2020): spectral layers that multiply low Fourier modes by learned complex weights and add a local linear skip, giving resolution-invariant PDE surrogates; 414,357 parameters for FNO-2D on Navier-Stokes, with AFNO and FourCastNet as token-mixer and weather deviations
- [Enformer](enformer.md) (2021): convolutional tower over 196,608 bp DNA followed by 11 relative-position transformer blocks, softmax pooling and human/mouse track heads; mean CAGE gene-expression Pearson 0.85 vs 0.81 for Basenji2, 251,221,292 parameters in the faithful SiNND block
- [AlphaFold 2](alphafold-2.md) (2021): Evoformer trunk over MSA and pair representations with triangular updates and an equivariant IPA structure module refining residue frames; CASP14 median backbone 0.96 Å Cα r.m.s.d.95, 92,702,032 parameters in the simplified SiNND block
- [MACE](mace.md) (2022): equivariant messages with products of up to three neighbors, so two layers suffice; energies and forces of molecules and materials; MACE-MP-0 covers 89 elements
- [ESM-2 / ESMFold](esm.md) (2022): protein language model ESM-2 up to 15B parameters and single-sequence folding head with 48 triangular folding blocks and a shared 8-block IPA structure module; 3,524,836,285 parameters in the simplified SiNND block, no MSA or templates
- [Pangu-Weather](pangu-weather.md) (2022): 3D Earth-specific transformer with 2 + 6 + 6 + 2 hierarchical shifted-window blocks forecasting 0.25° ERA5 weather at 13 pressure levels; 64,226,528 parameters per lead-time model, beats IFS on 3/5-day Z500 (134.5/296.7 vs 152.8/333.7 m²/s²), with Aurora described as its foundation-model successor
- [GraphCast](graphcast.md) (2022): multi-mesh graph neural network encoder-processor-decoder forecasting 227 ERA5 variables at 0.25° for 10 days; beats HRES on 90.3% of 1,380 targets, 36,348,131 parameters in the faithful block, with GenCast described as its diffusion ensemble successor
- [RFdiffusion](rfdiffusion.md) (2023): RoseTTAFold fine-tuned as an SE(3)-equivariant denoiser over residue frames, generating protein backbones from noise with motif, symmetry, hotspot and fold conditioning; 59,784,918 parameters in the simplified SiNND block, 19% experimental binder success over five targets
- [AlphaFold 3](alphafold-3.md) (2024): Pairformer trunk with a 4-block MSA module, ten recycles and a diffusion module over tokens and local atom windows that samples the all-atom structure in 200 steps; 355,170,714 parameters in the simplified SiNND block
