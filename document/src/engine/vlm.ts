import {see} from "./clip"
import {times} from "./rnn"
import {stack, Stack} from "./stack"
import {norm, plus} from "./transformer"
import {Weights} from "./weights"

export const imageTokens = (vision: Weights, w: Weights, image: Float64Array): Float64Array[] => {
    const {stream} = see(vision, image)
    const v = vision.tensors
    const t = w.tensors
    return stream[stream.length - 1].slice(1).map((r) => {
        const hidden = plus(times(t["m.up"], norm(r, v["v.n.g"], v["v.n.b"])), t["m.up.b"].data).map((x) => Math.max(x, 0))
        return plus(times(t["m.down"], hidden), t["m.down.b"].data)
    })
}

export interface Reading extends Stack {
    scores: Float64Array[]
}

export const forward = ({tensors: t, about}: Weights, image: Float64Array[], tokens: number[]): Reading => {
    const d = t.token.shape[1]
    const row = (name: string, i: number) => Float64Array.from(t[name].data.subarray(i * d, (i + 1) * d))
    const rows = [...image, ...tokens.map((x) => row("token", x))].map((r, i) => plus(r, row("position", i)))
    const result = stack(t, rows, Number(about.heads))
    const last = result.stream[result.stream.length - 1]
    return {...result, scores: last.map((x) => plus(times(t.V, norm(x, t["n.g"], t["n.b"])), t.c.data))}
}

const best = (x: Float64Array) => x.reduce((b, v, i) => (v > x[b] ? i : b), 0)

// Greedy decoding until <end>. Returns the token ids of the question, ?, and the answer.
export const answer = (w: Weights, image: Float64Array[], question: string[]): number[] => {
    const vocabulary = w.about.vocabulary as string[]
    const tokens = [...question, "?"].map((x) => vocabulary.indexOf(x))
    const start = tokens.length
    while (tokens.length - start < Number(w.about.longest)) {
        const {scores} = forward(w, image, tokens)
        const next = best(scores[scores.length - 1])
        if (vocabulary[next] === "<end>") break
        tokens.push(next)
    }
    return tokens
}
