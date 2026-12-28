import {ComponentType, lazy} from "react"
import {Localized} from "./i18n"

export const REPO = "https://github.com/robotics-study/ai_basic"
export const HOME = "https://robotics-study.github.io/ai_basic/"

export type SectionId = "vision" | "sequence" | "attention" | "language" | "multimodal"

export interface SectionInfo {
    id: SectionId
    title: Localized
    desc: Localized
    body: ComponentType
}

export const SECTIONS: SectionInfo[] = [
    {
        id: "vision", title: {en: "Vision", ko: "Vision"}, body: lazy(() => import("./pages/intro/Vision")),
        desc: {
            en: "Convolutional networks for images: convolution, pooling and feature maps.",
            ko: "이미지를 다루는 convolutional network. Convolution, pooling, feature map을 다룬다.",
        },
    },
    {
        id: "sequence", title: {en: "Sequence Models", ko: "Sequence Models"}, body: lazy(() => import("./pages/intro/Sequence")),
        desc: {
            en: "Recurrent networks for sequences of variable length, and the vanishing gradient.",
            ko: "길이가 일정하지 않은 sequence를 다루는 recurrent network와 vanishing gradient.",
        },
    },
    {
        id: "attention", title: {en: "Attention Models", ko: "Attention Models"}, body: lazy(() => import("./pages/intro/AttentionModels")),
        desc: {
            en: "Attention between two sequences, and models built from self-attention.",
            ko: "두 sequence 사이의 attention과 self-attention으로 구성한 모델.",
        },
    },
    {
        id: "language", title: {en: "Language Models", ko: "Language Models"}, body: lazy(() => import("./pages/intro/Language")),
        desc: {
            en: "Tokenization, architecture, decoding and post-training of large language models.",
            ko: "Large language model의 tokenization, 구조, decoding, post-training.",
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
        slug: "cnn", section: "vision", title: {en: "Convolutional Networks (CNN)", ko: "CNN"}, body: lazy(() => import("./pages/Cnn")),
        topics: ["CNN"], source: {python: "python/ai/vision/cnn.py", typescript: "document/src/engine/cnn.ts"},
        blurb: {
            en: "Neurons, cross-entropy, gradient descent and backpropagation, then convolution, pooling and the receptive field, with the activations of a digit classifier shown in 3D.",
            ko: "Neuron, cross-entropy, gradient descent, backpropagation을 소개한 뒤 convolution, pooling, receptive field를 다루고, 숫자 분류 모델의 activation을 3D로 나타낸다.",
        },
    },
    {
        slug: "rnn", section: "sequence", title: {en: "Recurrent Networks (RNN)", ko: "RNN"}, body: lazy(() => import("./pages/Rnn")),
        topics: ["RNN"], source: {python: "python/ai/sequence/rnn.py", typescript: "document/src/engine/rnn.ts"},
        blurb: {
            en: "Character-level language modelling, a derivation of backpropagation through time, a bound on the gradient, and a measurement of the vanishing gradient.",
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
            en: "Multi-head self-attention, position embeddings, residual connections and layer normalisation, compared with an LSTM of similar size.",
            ko: "Multi-head self-attention, position embedding, residual connection, layer normalization을 다루고, 비슷한 크기의 LSTM과 비교한다.",
        },
    },
    {
        slug: "llm", section: "language", title: {en: "Large Language Models (LLM)", ko: "LLM"}, body: lazy(() => import("./pages/Llm")),
        topics: ["BPE", "RoPE", "GQA", "SwiGLU", "Top-p", "RLHF", "DPO", "LoRA"],
        source: {python: "python/ai/language/llm.py", typescript: "document/src/engine/llm.ts"},
        blurb: {
            en: "Subword tokens, rotary positions, grouped-query attention and SwiGLU in a small pretrained model, with scaling laws, decoding, int8 weights and post-training.",
            ko: "Subword token, rotary position, grouped-query attention, SwiGLU를 갖춘 작은 pretrained 모델과 scaling law, decoding, int8 weight, post-training.",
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
