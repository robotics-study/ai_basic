import {ComponentType, lazy} from "react"
import {Localized} from "./i18n"

export interface PageInfo {
    slug: string
    title: Localized
    blurb: Localized
    body: ComponentType
}

// 배열 순서가 읽는 순서다.
export const PAGES: PageInfo[] = [
    {
        slug: "cnn", title: {en: "Convolutional Networks (CNN)", ko: "CNN"}, body: lazy(() => import("./pages/Cnn")),
        blurb: {
            en: "Convolution, parameter sharing, pooling and the receptive field, with the activations of a digit classifier shown in 3D.",
            ko: "Convolution, parameter sharing, pooling, receptive field를 다루고, 숫자 분류 모델의 activation을 3D로 나타낸다.",
        },
    },
    {
        slug: "rnn", title: {en: "Recurrent Networks (RNN)", ko: "RNN"}, body: lazy(() => import("./pages/Rnn")),
        blurb: {
            en: "Character-level language modelling, backpropagation through time, and a measurement of the vanishing gradient.",
            ko: "글자 단위 language model, backpropagation through time, vanishing gradient의 측정.",
        },
    },
    {
        slug: "lstm", title: {en: "Long Short-Term Memory (LSTM)", ko: "LSTM"}, body: lazy(() => import("./pages/Lstm")),
        blurb: {
            en: "Cell state and gating, the gradient along the cell state, and an empirical comparison with the RNN.",
            ko: "Cell state와 gate의 정식화, cell state를 따르는 기울기의 분석, RNN과의 실험적 비교.",
        },
    },
]

// 아직 쓰지 않은 주제. 홈에 순서만 보여 준다.
export const PLANNED: Localized[] = [
    {en: "Attention", ko: "Attention"},
    {en: "Transformer", ko: "Transformer"},
    {en: "Large language models", ko: "LLM"},
    {en: "Multimodal models", ko: "Multimodal"},
]
