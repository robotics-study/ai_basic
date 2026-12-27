import {times} from "./rnn"
import {Tensor, Weights} from "./weights"

export interface LlmBlock {
    keys: Float64Array[]            // [key-value head], already rotated
    values: Float64Array[]
    weights: Float64Array[]         // [query head][source]
    gate: Float64Array              // SwiGLU units before and after the product
    up: Float64Array
    hidden: Float64Array
    into: Float64Array
    mixed: Float64Array
    out: Float64Array
}

export interface LlmPosition {
    blocks: LlmBlock[]
    scores: Float64Array
}

const norm = (x: Float64Array, gain: Tensor): Float64Array => {
    const rms = Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length + 1e-5)
    return x.map((v, i) => v / rms * gain.data[i])
}

// Rotates each pair of components (i, i + d/2) by the angle t / 10000^(2i/d).
export const rotate = (x: Float64Array, t: number): Float64Array => {
    const half = x.length / 2
    const out = new Float64Array(x.length)
    for (let i = 0; i < half; i++) {
        const angle = t / 10000 ** (i / half)
        const [c, s] = [Math.cos(angle), Math.sin(angle)]
        out[i] = x[i] * c - x[i + half] * s
        out[i + half] = x[i] * s + x[i + half] * c
    }
    return out
}

const split = (x: Float64Array, size: number): Float64Array[] =>
    Array.from({length: x.length / size}, (_, h) => x.subarray(h * size, (h + 1) * size))

// Keys and values of earlier positions are kept, so each new token costs one position.
export const run = (w: Weights, tokens: number[], known: LlmPosition[] = []): LlmPosition[] => {
    const {tensors: t} = w
    const heads = Number(w.about.heads)
    const width = t.token.shape[1]
    const size = width / heads
    const positions = known.slice(0, tokens.length)
    for (let at = positions.length; at < tokens.length; at++) {
        let x = Float64Array.from(t.token.data.subarray(tokens[at] * width, (tokens[at] + 1) * width))
        const blocks: LlmBlock[] = []
        while (`b${blocks.length}.q` in t) {
            const b = `b${blocks.length}`
            const into = x
            const z = norm(x, t[`${b}.n1`])
            const queries = split(times(t[`${b}.q`], z), size).map((q) => rotate(q, at))
            const keys = split(times(t[`${b}.k`], z), size).map((k) => rotate(k, at))
            const values = split(times(t[`${b}.v`], z), size)
            const past = [...positions.map((p) => p.blocks[blocks.length]), {keys, values}]
            const share = heads / keys.length
            const read = new Float64Array(width)
            const weights = queries.map((q, h) => {
                const g = Math.floor(h / share)
                const score = past.map((p) => p.keys[g].reduce((s, v, i) => s + v * q[i], 0) / Math.sqrt(size))
                const top = Math.max(...score)
                const e = score.map((v) => Math.exp(v - top))
                const total = e.reduce((a, c) => a + c, 0)
                const a = Float64Array.from(e, (v) => v / total)
                past.forEach((p, j) => {
                    for (let i = 0; i < size; i++) read[h * size + i] += a[j] * p.values[g][i]
                })
                return a
            })
            const attended = times(t[`${b}.o`], read)
            const mixed = x.map((v, i) => v + attended[i])
            const y = norm(mixed, t[`${b}.n2`])
            const gate = times(t[`${b}.gate`], y)
            const up = times(t[`${b}.up`], y)
            const hidden = gate.map((g, i) => g / (1 + Math.exp(-g)) * up[i])
            const down = times(t[`${b}.down`], hidden)
            x = mixed.map((v, i) => v + down[i])
            blocks.push({keys, values, weights, gate, up, hidden, into, mixed, out: x})
        }
        positions.push({blocks, scores: times(t.token, norm(x, t.n))})
    }
    return positions
}
