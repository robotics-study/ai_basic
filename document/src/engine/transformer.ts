import {times} from "./rnn"
import {softmax, Tensor, Weights} from "./weights"

export interface BlockTrace {
    into: Float64Array              // the stream entering the block
    keys: Float64Array              // kept so that later positions can read this one
    values: Float64Array
    logits: Float64Array[]          // [head][source], sources 0..t
    weights: Float64Array[]
    mixed: Float64Array             // the stream after attention
    hidden: Float64Array            // feed-forward units after the ReLU
    out: Float64Array
}

export interface Position {
    blocks: BlockTrace[]
    scores: Float64Array
}

export const row = (m: Tensor, i: number): Float64Array => Float64Array.from(m.data.subarray(i * m.shape[1], (i + 1) * m.shape[1]))
export const plus = (a: Float64Array, b: ArrayLike<number>): Float64Array => a.map((v, i) => v + b[i])

export const norm = (x: Float64Array, gain: Tensor, bias: Tensor): Float64Array => {
    const mean = x.reduce((a, b) => a + b, 0) / x.length
    const scale = Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / x.length + 1e-5)
    return x.map((v, i) => (v - mean) / scale * gain.data[i] + bias.data[i])
}

// A position never reads later ones, so everything computed for a prefix stays valid when the
// text grows. `known` holds those positions, and only the new ones are computed.
export const run = (w: Weights, tokens: number[], known: Position[] = []): Position[] => {
    const {tensors: t} = w
    const heads = Number(w.about.heads)
    const d = t.token.shape[1]
    const size = d / heads
    const positions = known.slice(0, tokens.length)
    for (let at = positions.length; at < tokens.length; at++) {
        let x = plus(row(t.token, tokens[at]), row(t.position, at))
        const blocks: BlockTrace[] = []
        while (`b${blocks.length}.q` in t) {
            const b = `b${blocks.length}`
            const into = x
            const z = norm(x, t[`${b}.n1.g`], t[`${b}.n1.b`])
            const [query, keys, values] = ["q", "k", "v"].map((m) => times(t[`${b}.${m}`], z))
            const past = [...positions.map((p) => p.blocks[blocks.length]), {keys, values}]
            const logits: Float64Array[] = []
            const weights: Float64Array[] = []
            const read = new Float64Array(d)
            for (let from = 0; from < d; from += size) {
                const score = Float64Array.from(past, (p) => {
                    let sum = 0
                    for (let i = from; i < from + size; i++) sum += query[i] * p.keys[i]
                    return sum / Math.sqrt(size)
                })
                const share = softmax(score)
                past.forEach((p, j) => {
                    for (let i = from; i < from + size; i++) read[i] += share[j] * p.values[i]
                })
                logits.push(score)
                weights.push(share)
            }
            const mixed = plus(x, times(t[`${b}.o`], read))
            const hidden = plus(times(t[`${b}.up`], norm(mixed, t[`${b}.n2.g`], t[`${b}.n2.b`])), t[`${b}.up.b`].data)
                .map((v) => Math.max(v, 0))
            x = plus(plus(mixed, times(t[`${b}.down`], hidden)), t[`${b}.down.b`].data)
            blocks.push({into, keys, values, logits, weights, mixed, hidden, out: x})
        }
        positions.push({blocks, scores: plus(times(t.V, norm(x, t["n.g"], t["n.b"])), t.c.data)})
    }
    return positions
}
