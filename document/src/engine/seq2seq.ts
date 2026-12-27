import {cell} from "./lstm"
import {times, timesT} from "./rnn"
import {softmax, Tensor, Weights} from "./weights"

export interface DecoderStep {
    before: Float64Array        // decoder state that asks the question
    logits: Float64Array        // q . k / sqrt(d), one per word
    weights: Float64Array
    context: Float64Array
    state: Float64Array
    scores: Float64Array
    symbol: number
}

const column = (m: Tensor, j: number): Float64Array =>
    Float64Array.from({length: m.shape[0]}, (_, i) => m.data[i * m.shape[1] + j])

const add = (first: Float64Array, ...rest: ArrayLike<number>[]): Float64Array =>
    first.map((v, i) => rest.reduce((s, x) => s + x[i], v))

// The hidden state after every word, and the last cell state.
export const encode = ({tensors: t}: Weights, words: number[]): {states: Float64Array[]; c: Float64Array} => {
    let h: Float64Array = new Float64Array(t["enc.U"].shape[1])
    let c: Float64Array = h
    const states = words.map((word) => {
        const next = cell(add(times(t["enc.U"], h), column(t["enc.W"], word), t["enc.b"].data), c)
        h = next.h
        c = next.c
        return h
    })
    return {states, c}
}

export const attend = ({tensors: t}: Weights, s: Float64Array, states: Float64Array[]) => {
    const query = times(t.Wq, s)
    // q . (Wk h) = (Wk^T q) . h, so one product serves every word.
    const asked = timesT(t.Wk, query)
    const logits = Float64Array.from(states, (h) => h.reduce((sum, v, i) => sum + v * asked[i], 0) / Math.sqrt(query.length))
    const weights = softmax(logits)
    const mixed = states[0].map((_, i) => states.reduce((sum, h, j) => sum + weights[j] * h[i], 0))
    return {logits, weights, context: times(t.Wv, mixed)}
}

// Chooses the most likely action at every step until the model chooses `stop`.
export const decode = (w: Weights, words: number[], stop: number, limit = 40): DecoderStep[] => {
    const {tensors: t} = w
    const encoded = encode(w, words)
    let {c} = encoded
    let s = encoded.states[encoded.states.length - 1]
    let last = stop
    const steps: DecoderStep[] = []
    while (steps.length < limit && (!steps.length || last !== stop)) {
        const {logits, weights, context} = attend(w, s, encoded.states)
        const z = add(times(t["dec.U"], s), column(t["dec.W"], last), times(t["dec.C"], context), t["dec.b"].data)
        const before = s
        const next = cell(z, c)
        s = next.h
        c = next.c
        const scores = add(times(t.V, s), t.c.data)
        last = scores.indexOf(Math.max(...scores))
        steps.push({before, logits, weights, context, state: s, scores, symbol: last})
    }
    return steps
}
