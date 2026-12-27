import {LstmStep} from "../engine/lstm"
import {RnnStep} from "../engine/rnn"
import {Weights} from "../engine/weights"
import {Kind, Link, PlaneName, StepData, Unit} from "./LayerView"

// LSTM의 weight는 네 블록이 이 순서로 쌓여 있다.
const BLOCK: Partial<Record<PlaneName, number>> = {input: 0, forget: 1, candidate: 2, output: 3}
const STRONGEST = 14

export interface Detail {
    links: Link[]
    usesInput: boolean
    formula: string          // TeX
}

export const planesOf = (kind: Kind, plain: RnnStep[], gated: LstmStep[], at: number): StepData["planes"] => {
    const zero = new Float64Array(256)
    if (kind === "rnn") return {hPrev: plain[at - 1]?.h ?? zero, h: plain[at].h}
    const {c, h, before, forget, input, output, content} = gated[at]
    // cell의 값은 범위가 정해져 있지 않으므로 tanh로 눌러 칠한다.
    return {
        hPrev: gated[at - 1]?.h ?? zero, cPrev: before.map(Math.tanh), c: c.map(Math.tanh), h,
        forget, input, output, candidate: content,
    }
}

const f = (x: number) => x.toFixed(2)
const p = (x: number) => (x < 0 ? `(${f(x)})` : f(x))

// 선택한 unit의 값을 계산하는 식과, 그 unit이 읽는 이전 layer의 unit들.
export const explain = (kind: Kind, w: Weights, unit: Unit, step: StepData, gated: LstmStep): Detail | null => {
    const {plane, k} = unit
    if (plane === "hPrev" || plane === "cPrev") return null
    const same = (planes: PlaneName[]): Link[] => planes.map((name) => ({plane: name, k, positive: true}))
    if (kind === "lstm" && plane === "c") {
        const {forget, input, content, before, c} = gated
        return {
            links: same(["cPrev", "forget", "input", "candidate"]), usesInput: false,
            formula: `c_t = f_t\\, c_{t-1} + i_t\\, g_t = ${f(forget[k])} \\times ${p(before[k])} + ${f(input[k])} \\times ${p(content[k])} = ${f(c[k])}`,
        }
    }
    if (kind === "lstm" && plane === "h") {
        const {output, c, h} = gated
        return {
            links: same(["c", "output"]), usesInput: false,
            formula: `h_t = o_t \\tanh(c_t) = ${f(output[k])} \\times \\tanh(${f(c[k])}) = ${f(h[k])}`,
        }
    }
    const {W, U, b} = w.tensors
    const row = kind === "rnn" ? k : BLOCK[plane]! * 256 + k
    const parts = Array.from(step.planes.hPrev!, (h, j) => U.data[row * 256 + j] * h)
    const strongest = parts.map((_, j) => j).sort((i, j) => Math.abs(parts[j]) - Math.abs(parts[i])).slice(0, STRONGEST)
    const fromInput = W.data[row * W.shape[1] + step.token]
    const fromState = parts.reduce((s, x) => s + x, 0)
    const squash = kind === "rnn" || plane === "candidate" ? "\\tanh" : "\\sigma"
    return {
        links: strongest.map((j) => ({plane: "hPrev", k: j, positive: parts[j] >= 0})), usesInput: true,
        formula: `${squash}\\big(\\underbrace{${f(fromInput)}}_{W x_t} + \\underbrace{${p(fromState)}}_{U h_{t-1}} + \\underbrace{${p(b.data[row])}}_{b}\\big) = ${f(step.planes[plane]![k])}`,
    }
}
