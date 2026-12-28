import {ComponentType, lazy} from "react"
import {Localized} from "./i18n"

export const REPO = "https://github.com/robotics-study/ai_basic"
export const HOME = "https://robotics-study.github.io/ai_basic/"

export type SectionId = "foundations" | "vision" | "sequence" | "attention" | "representation" | "generative" | "language" | "multimodal"

export interface SectionInfo {
    id: SectionId
    title: Localized
    desc: Localized
    body: ComponentType
}

export const SECTIONS: SectionInfo[] = [
    {
        id: "foundations", title: {en: "Foundations", ko: "Foundations"}, body: lazy(() => import("./pages/intro/Foundations")),
        desc: {
            en: "Loss functions, layers, derivatives, optimization and generalization, on which every later model depends.",
            ko: "Loss, layer, 미분의 계산, optimization, generalization. 이후의 모든 모델이 여기에 의존한다.",
        },
    },
    {
        id: "vision", title: {en: "Vision", ko: "Vision"}, body: lazy(() => import("./pages/intro/Vision")),
        desc: {
            en: "Convolutional networks for images: feature maps, architectures and transfer learning, object detection and segmentation.",
            ko: "이미지를 다루는 convolutional network. Feature map, architecture와 transfer learning, object detection, segmentation을 다룬다.",
        },
    },
    {
        id: "sequence", title: {en: "Sequence Models", ko: "Sequence Models"}, body: lazy(() => import("./pages/intro/Sequence")),
        desc: {
            en: "Models that predict the next symbol from counts, from word vectors, and from the state of a recurrent network.",
            ko: "횟수, word vector, recurrent network의 state로 다음 기호를 예측하는 모델.",
        },
    },
    {
        id: "attention", title: {en: "Attention Models", ko: "Attention Models"}, body: lazy(() => import("./pages/intro/AttentionModels")),
        desc: {
            en: "Attention between two sequences, models built from self-attention, and their pretraining.",
            ko: "두 sequence 사이의 attention, self-attention으로 구성한 모델과 그 pretraining.",
        },
    },
    {
        id: "representation", title: {en: "Representation Learning", ko: "Representation Learning"}, body: lazy(() => import("./pages/intro/Representation")),
        desc: {
            en: "Encoders trained on images without labels, and their evaluation with a linear probe.",
            ko: "Label이 없는 이미지로 학습하는 encoder와 linear probe를 이용한 평가.",
        },
    },
    {
        id: "generative", title: {en: "Generative Models", ko: "Generative Models"}, body: lazy(() => import("./pages/intro/Generative")),
        desc: {
            en: "Models of continuous data that generate new samples: latent variables, diffusion and flows.",
            ko: "연속적인 데이터의 분포를 학습하여 새 sample을 생성하는 모델. Latent variable, diffusion, flow를 다룬다.",
        },
    },
    {
        id: "language", title: {en: "Language Models", ko: "Language Models"}, body: lazy(() => import("./pages/intro/Language")),
        desc: {
            en: "Architecture and decoding of large language models, instruction tuning, and reasoning.",
            ko: "Large language model의 구조와 decoding, instruction tuning, reasoning.",
        },
    },
    {
        id: "multimodal", title: {en: "Multimodal Models", ko: "Multimodal Models"}, body: lazy(() => import("./pages/intro/Multimodal")),
        desc: {
            en: "Models that combine images with text, and models that output robot actions.",
            ko: "이미지와 텍스트를 함께 다루는 모델과 robot action을 출력하는 모델.",
        },
    },
]

export interface PageInfo {
    slug: string
    section: SectionId
    title: Localized
    blurb: Localized
    topics: string[]
    source: {python: string; typescript: string}
    body: ComponentType
}

// 배열 순서가 읽는 순서다.
export const PAGES: PageInfo[] = [
    {
        slug: "linear-models", section: "foundations", title: {en: "Linear Models and Maximum Likelihood", ko: "Linear Model과 Maximum Likelihood"}, body: lazy(() => import("./pages/LinearModels")),
        topics: ["Maximum likelihood", "Softmax", "Cross-entropy"],
        source: {python: "python/ai/foundations/linear.py", typescript: "document/src/engine/linear.ts"},
        blurb: {
            en: "Squared error and cross-entropy derived from maximum likelihood, convexity of both objectives, separable data, and the classifications a linear model cannot represent, with gradient descent on two weights in 3D.",
            ko: "Maximum likelihood에서 유도한 squared error와 cross-entropy, 두 목적함수의 convexity, separable한 데이터, linear model이 표현할 수 없는 분류를 다루고, 두 weight에 대한 gradient descent를 3D로 나타낸다.",
        },
    },
    {
        slug: "mlp", section: "foundations", title: {en: "Multilayer Perceptrons and Approximation", ko: "Multilayer Perceptron과 근사"}, body: lazy(() => import("./pages/Mlp")),
        topics: ["MLP", "Universal approximation"],
        source: {python: "python/ai/foundations/mlp.py", typescript: "document/src/engine/mlp.ts"},
        blurb: {
            en: "Neurons, layers and activation functions, the number of linear pieces of a ReLU network, universal approximation in one dimension and depth separation, with a network trained in the browser and every unit shown in 3D.",
            ko: "Neuron, layer, activation function, ReLU 신경망의 선형 조각의 수, 일차원 universal approximation, depth에 의한 차이를 다루고, 브라우저에서 학습하는 신경망의 모든 unit을 3D로 나타낸다.",
        },
    },
    {
        slug: "backpropagation", section: "foundations", title: {en: "Backpropagation and Automatic Differentiation", ko: "Backpropagation과 Automatic Differentiation"}, body: lazy(() => import("./pages/Backpropagation")),
        topics: ["Backpropagation", "Automatic differentiation"],
        source: {python: "python/ai/foundations/autodiff.py", typescript: "document/src/engine/autodiff.ts"},
        blurb: {
            en: "Computational graphs, forward and reverse mode and their cost, the backpropagation theorem for layers, checkpointing and the gradient check, with a 3D graph of any expression the reader types.",
            ko: "Computational graph, forward mode와 reverse mode의 유도와 계산량, layer에 대한 backpropagation 정리, checkpointing, gradient check를 다루고, 직접 입력한 식의 graph를 3D로 나타낸다.",
        },
    },
    {
        slug: "optimization", section: "foundations", title: {en: "Optimization", ko: "Optimization"}, body: lazy(() => import("./pages/Optimization")),
        topics: ["SGD", "Momentum", "Adam", "Muon"],
        source: {python: "python/ai/foundations/optimization.py", typescript: "document/src/engine/optimization.ts"},
        blurb: {
            en: "Convergence rates of gradient descent and momentum, the error caused by gradient noise, Adam and a case in which it fails, AdamW, schedules, Muon and muP, with the optimizers compared on 3D surfaces and on a network that learns an arm torque.",
            ko: "Gradient descent와 momentum의 수렴 속도, gradient noise가 만드는 오차, Adam과 그 실패 사례, AdamW, schedule, Muon, muP를 다루고, 3D 곡면과 arm의 torque를 학습하는 신경망에서 optimizer를 비교한다.",
        },
    },
    {
        slug: "normalization", section: "foundations", title: {en: "Initialization, Normalization, Residual Connections", ko: "Initialization, Normalization, Residual Connection"}, body: lazy(() => import("./pages/Normalization")),
        topics: ["Initialization", "Batch normalization", "Layer normalization", "Residual connection"],
        source: {python: "python/ai/foundations/mlp.py", typescript: "document/src/engine/mlp.ts"},
        blurb: {
            en: "Variance propagation and the initial weights, the Jacobian of batch and layer normalization, and the expansion of residual networks into paths, with the activations and gradients of up to 40 layers in 3D.",
            ko: "분산의 전파와 weight의 초깃값, batch normalization과 layer normalization의 Jacobian, residual network의 경로 전개를 다루고, 최대 40개 layer의 activation과 gradient를 3D로 나타낸다.",
        },
    },
    {
        slug: "generalization", section: "foundations", title: {en: "Generalization and Regularization", ko: "Generalization과 Regularization"}, body: lazy(() => import("./pages/Generalization")),
        topics: ["Bias and variance", "Regularization", "Double descent", "Dropout"],
        source: {python: "python/ai/foundations/generalization.py", typescript: "document/src/engine/generalization.ts"},
        blurb: {
            en: "Bias and variance, weight decay as a prior, the minimum-norm solution of gradient descent, dropout, data augmentation and double descent, with a random-feature regression of an arm torque in 3D.",
            ko: "Bias와 variance, prior로서의 weight decay, gradient descent가 도달하는 minimum-norm 해, dropout, data augmentation, double descent를 다루고, arm의 torque에 대한 random feature regression을 3D로 나타낸다.",
        },
    },
    {
        slug: "cnn", section: "vision", title: {en: "Convolutional Networks (CNN)", ko: "CNN"}, body: lazy(() => import("./pages/Cnn")),
        topics: ["CNN"], source: {python: "python/ai/vision/cnn.py", typescript: "document/src/engine/cnn.ts"},
        blurb: {
            en: "Convolution, pooling, their gradients and the receptive field, with the activations of a digit classifier shown in 3D.",
            ko: "Convolution, pooling, 두 연산의 gradient, receptive field를 다루고, 숫자 분류 모델의 activation을 3D로 나타낸다.",
        },
    },
    {
        slug: "cnn-architectures", section: "vision", title: {en: "CNN Architectures and Transfer Learning", ko: "CNN Architecture와 Transfer Learning"}, body: lazy(() => import("./pages/CnnArchitectures")),
        topics: ["ResNet", "Depthwise convolution", "Compound scaling", "Fine-tuning"],
        source: {python: "python/ai/vision/architectures.py", typescript: "document/src/engine/architectures.ts"},
        blurb: {
            en: "The receptive field of stacked layers and the influence within it, the cost of factorized convolutions, residual connections, compound scaling and fine-tuning, with every block of six published networks in 3D.",
            ko: "여러 layer의 receptive field와 그 안에서의 영향, convolution의 분해와 비용, residual connection, compound scaling, fine-tuning을 다루고, 발표된 신경망 여섯 개의 모든 block을 3D로 나타낸다.",
        },
    },
    {
        slug: "object-detection", section: "vision", title: {en: "Object Detection", ko: "Object Detection"}, body: lazy(() => import("./pages/ObjectDetection")),
        topics: ["IoU", "Focal loss", "NMS", "DETR", "Average precision"],
        source: {python: "python/ai/vision/detection.py", typescript: "document/src/engine/detection.ts"},
        blurb: {
            en: "IoU and average precision, anchors, one-stage and two-stage detectors, the gradient of the focal loss, non-maximum suppression and set prediction, with a trained detector whose thresholds can be changed.",
            ko: "IoU와 average precision, anchor, one-stage detector와 two-stage detector, focal loss의 gradient, non-maximum suppression, set prediction을 다루고, 학습한 detector의 결과를 threshold를 바꾸며 확인한다.",
        },
    },
    {
        slug: "segmentation", section: "vision", title: {en: "Segmentation and Dense Prediction", ko: "Segmentation과 Dense Prediction"}, body: lazy(() => import("./pages/Segmentation")),
        topics: ["Transposed convolution", "U-Net", "Dice loss", "Promptable segmentation"],
        source: {python: "python/ai/vision/segmentation.py", typescript: "document/src/engine/segmentation.ts"},
        blurb: {
            en: "Transposed convolution as the adjoint of convolution, U-Net, dilation, Dice loss and cross-entropy, mean IoU and masks of single objects, with all activations of a trained U-Net in 3D.",
            ko: "Convolution의 adjoint인 transposed convolution, U-Net, dilation, Dice loss와 cross-entropy, mean IoU, 물체별 mask를 다루고, 학습한 U-Net의 모든 activation을 3D로 나타낸다.",
        },
    },
    {
        slug: "word-embeddings", section: "sequence", title: {en: "Language Modeling and Word Embeddings", ko: "Language Modeling과 Word Embedding"}, body: lazy(() => import("./pages/WordEmbeddings")),
        topics: ["n-gram", "Kneser–Ney", "Perplexity", "word2vec", "GloVe"],
        source: {python: "python/ai/sequence/embeddings.py", typescript: "document/src/engine/embeddings.ts"},
        blurb: {
            en: "n-gram models as maximum likelihood, smoothing, a neural language model, and the optimum of negative sampling as shifted pointwise mutual information, with word vectors in 3D.",
            ko: "Maximum likelihood로서의 n-gram 모델과 smoothing, neural language model, negative sampling의 최적해인 shifted pointwise mutual information을 다루고, word vector를 3D로 나타낸다.",
        },
    },
    {
        slug: "rnn", section: "sequence", title: {en: "Recurrent Networks (RNN)", ko: "RNN"}, body: lazy(() => import("./pages/Rnn")),
        topics: ["RNN"], source: {python: "python/ai/sequence/rnn.py", typescript: "document/src/engine/rnn.ts"},
        blurb: {
            en: "Character-level language modeling, a derivation of backpropagation through time, a bound on the gradient, and a measurement of the vanishing gradient.",
            ko: "글자 단위 language model, backpropagation through time의 유도, gradient의 상한, vanishing gradient의 측정.",
        },
    },
    {
        slug: "lstm", section: "sequence", title: {en: "Long Short-Term Memory (LSTM)", ko: "LSTM"}, body: lazy(() => import("./pages/Lstm")),
        topics: ["LSTM"], source: {python: "python/ai/sequence/lstm.py", typescript: "document/src/engine/lstm.ts"},
        blurb: {
            en: "Cell state and gating, the complete gradient, peephole connections and the GRU, and an empirical comparison with the RNN.",
            ko: "Cell state와 gate의 정식화, 전체 gradient의 유도, peephole connection과 GRU, RNN과의 실험 비교.",
        },
    },
    {
        slug: "attention", section: "attention", title: {en: "Attention", ko: "Attention"}, body: lazy(() => import("./pages/Attention")),
        topics: ["Cross-attention", "Query · Key · Value"],
        source: {python: "python/ai/attention/seq2seq.py", typescript: "document/src/engine/seq2seq.ts"},
        blurb: {
            en: "The fixed-length bottleneck, additive and scaled dot-product attention, the gradient through the softmax, and the alignment learned by a model that translates robot commands into actions.",
            ko: "Fixed-length vector의 bottleneck, additive attention과 scaled dot-product attention, softmax를 통과하는 gradient, 로봇 명령을 action sequence로 번역하는 모델이 학습한 alignment.",
        },
    },
    {
        slug: "transformer", section: "attention", title: {en: "Transformer", ko: "Transformer"}, body: lazy(() => import("./pages/Transformer")),
        topics: ["Self-attention", "Transformer"],
        source: {python: "python/ai/attention/transformer.py", typescript: "document/src/engine/transformer.ts"},
        blurb: {
            en: "Multi-head self-attention, position embeddings, residual connections and layer normalization, compared with an LSTM of similar size.",
            ko: "Multi-head self-attention, position embedding, residual connection, layer normalization을 다루고, 비슷한 크기의 LSTM과 비교한다.",
        },
    },
    {
        slug: "pretraining", section: "attention", title: {en: "Pretrained Transformers: BERT, GPT, T5", ko: "Pretrained Transformer: BERT, GPT, T5"}, body: lazy(() => import("./pages/Pretraining")),
        topics: ["BERT", "GPT", "T5", "Pseudo-likelihood", "Fine-tuning"],
        source: {python: "python/ai/attention/pretraining.py", typescript: "document/src/engine/pretraining.ts"},
        blurb: {
            en: "Masked, causal and span objectives, what each of them estimates, and fine-tuning, with three small models trained on the same text.",
            ko: "Masked, causal, span 목적함수가 각각 무엇을 추정하는지 유도하고, 같은 글로 학습한 작은 모델 세 개로 예측과 fine-tuning을 비교한다.",
        },
    },
    {
        slug: "vision-transformer", section: "attention", title: {en: "Vision Transformer", ko: "Vision Transformer"}, body: lazy(() => import("./pages/VisionTransformer")),
        topics: ["Patch embedding", "Class token", "Inductive bias", "Window attention", "Distillation", "Registers"],
        source: {python: "python/ai/vision/vit.py", typescript: "document/src/engine/vit.ts"},
        blurb: {
            en: "Image patches as tokens, the symmetry that distinguishes attention from convolution, window attention, distillation and registers, with a small model compared with a CNN on equal training data.",
            ko: "이미지의 patch를 token으로 다루는 모델. Attention과 convolution의 차이인 대칭성, window attention, distillation, register를 다루고, 같은 학습 데이터에서 작은 모델을 CNN과 비교한다.",
        },
    },
    {
        slug: "self-supervised", section: "representation", title: {en: "Self-Supervised Visual Representations", ko: "Self-Supervised Visual Representation"}, body: lazy(() => import("./pages/SelfSupervised")),
        topics: ["InfoNCE", "Alignment and uniformity", "Mutual information", "Collapse", "MAE", "I-JEPA"],
        source: {python: "python/ai/representation/contrastive.py", typescript: "document/src/engine/contrastive.ts"},
        blurb: {
            en: "Contrastive learning and its bound on mutual information, the collapse of objectives without negatives, and masked prediction, with embeddings of digits on a sphere during training.",
            ko: "Contrastive learning과 mutual information의 하한, negative가 없는 목적함수의 collapse, masked prediction을 다루고, 학습 중에 구면 위에서 움직이는 숫자의 embedding을 확인한다.",
        },
    },
    {
        slug: "vae", section: "generative", title: {en: "Variational Autoencoders", ko: "Variational Autoencoder"}, body: lazy(() => import("./pages/Vae")),
        topics: ["Latent variables", "ELBO", "Reparameterization", "Posterior collapse", "β-VAE"],
        source: {python: "python/ai/generative/vae.py", typescript: "document/src/engine/vae.ts"},
        blurb: {
            en: "The evidence lower bound and its gap, the reparameterized gradient and posterior collapse, with a two-dimensional latent space of handwritten digits.",
            ko: "Evidence lower bound와 log-likelihood의 차이, reparameterization을 이용한 gradient, posterior collapse를 다루고, 손글씨 숫자의 2차원 latent space를 확인한다.",
        },
    },
    {
        slug: "diffusion", section: "generative", title: {en: "Diffusion Models", ko: "Diffusion Model"}, body: lazy(() => import("./pages/Diffusion")),
        topics: ["Denoising score matching", "DDPM", "DDIM", "Probability-flow ODE", "Classifier-free guidance", "U-Net"],
        source: {python: "python/ai/generative/diffusion.py", typescript: "document/src/engine/diffusion.ts"},
        blurb: {
            en: "Noise prediction as an estimate of the score, sampling with a stochastic or an ordinary differential equation, and guidance, with a small U-Net that generates digits.",
            ko: "Noise 예측이 score의 추정임을 보이고, SDE와 ODE를 이용한 sampling과 guidance를 다룬다. 작은 U-Net이 숫자를 생성한다.",
        },
    },
    {
        slug: "flow-matching", section: "generative", title: {en: "Flow Matching", ko: "Flow Matching"}, body: lazy(() => import("./pages/FlowMatching")),
        topics: ["Continuity equation", "Conditional flow matching", "Rectified flow", "Optimal transport"],
        source: {python: "python/ai/generative/flow.py", typescript: "document/src/engine/flow.ts"},
        blurb: {
            en: "Regression on a velocity field that transports noise to data, its relation to diffusion, and the straightening of trajectories by rectification.",
            ko: "Noise를 데이터로 옮기는 velocity field의 regression, diffusion과의 관계, rectification에 의한 trajectory의 직선화를 다룬다.",
        },
    },
    {
        slug: "llm", section: "language", title: {en: "Large Language Models (LLM)", ko: "LLM"}, body: lazy(() => import("./pages/Llm")),
        topics: ["BPE", "RoPE", "GQA", "SwiGLU", "Top-p"],
        source: {python: "python/ai/language/llm.py", typescript: "document/src/engine/llm.ts"},
        blurb: {
            en: "Subword tokens, rotary positions, grouped-query attention and SwiGLU in a small pretrained model, with scaling laws, decoding and int8 weights.",
            ko: "Subword token, rotary position, grouped-query attention, SwiGLU를 갖춘 작은 pretrained 모델과 scaling law, decoding, int8 weight.",
        },
    },
    {
        slug: "instruction-tuning", section: "language", title: {en: "Instruction Tuning and LoRA", ko: "Instruction Tuning과 LoRA"}, body: lazy(() => import("./pages/InstructionTuning")),
        topics: ["Loss mask", "Chat template", "Adapter", "LoRA", "Prefix tuning"],
        source: {python: "python/ai/language/lora.py", typescript: "document/src/engine/lora.ts"},
        blurb: {
            en: "The masked objective on instructions and answers, adapters, the gradient and the rank of LoRA updates, and prefix tuning, with trained adapters of a small language model.",
            ko: "Instruction과 답에 대한 masked 목적함수, adapter, LoRA의 gradient와 update의 rank, prefix tuning을 다루고, 작은 language model에 학습한 adapter를 적용한다.",
        },
    },
    {
        slug: "reasoning", section: "language", title: {en: "Reasoning and Test-Time Compute", ko: "Reasoning과 Test-Time Compute"}, body: lazy(() => import("./pages/Reasoning")),
        topics: ["Chain of thought", "Best-of-N", "Self-consistency", "Verifier", "Search"],
        source: {python: "python/ai/language/reasoning.py", typescript: "document/src/engine/reasoning.ts"},
        blurb: {
            en: "What intermediate tokens add to a transformer of fixed depth, and the accuracy of best-of-N, majority voting and search, measured on a small model that adds numbers.",
            ko: "깊이가 고정된 transformer에 중간 token이 더하는 것, best-of-N, majority vote, search의 정확도를 유도하고, 덧셈을 하는 작은 모델에서 측정한다.",
        },
    },
    {
        slug: "vlm", section: "multimodal", title: {en: "Vision-Language Models (VLM)", ko: "VLM"}, body: lazy(() => import("./pages/Vlm")),
        topics: ["ViT", "CLIP", "InfoNCE", "SigLIP", "LLaVA", "Projector", "VQA"],
        source: {python: "python/ai/multimodal/vlm.py", typescript: "document/src/engine/vlm.ts"},
        blurb: {
            en: "A Vision Transformer and CLIP trained on synthetic scenes, a test of compositional understanding, and a decoder that reads the frozen image tokens to describe scenes and answer questions.",
            ko: "합성 장면으로 학습한 Vision Transformer와 CLIP, compositional understanding 실험, frozen image token을 입력으로 받아 장면을 설명하고 질문에 답하는 decoder.",
        },
    },
    {
        slug: "vla", section: "multimodal", title: {en: "Vision-Language-Action Models (VLA)", ko: "VLA"}, body: lazy(() => import("./pages/Vla")),
        topics: ["RT-2", "Action tokens", "Flow matching", "Action chunking", "Behavior cloning", "DART", "Co-fine-tuning", "Robot arm"],
        source: {python: "python/ai/action/vla.py", typescript: "document/src/engine/vla.ts"},
        blurb: {
            en: "The vision-language model with action tokens in its vocabulary, fine-tuned on demonstrations to drive a simulated arm, with a test of transfer to an instruction the robot data never contains.",
            ko: "Vision-language model의 vocabulary에 action token을 추가하고 demonstration으로 fine-tuning하여 시뮬레이션 로봇 팔을 제어한다. 로봇 데이터에 없는 instruction으로의 transfer를 시험한다.",
        },
    },
]
