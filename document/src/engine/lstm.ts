import {drive, lossGradient, norm, read, timesT} from "./rnn"
import {Weights} from "./weights"

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))

export interface Cell {
    h: Float64Array
    c: Float64Array
    before: Float64Array        // the cell before this step
    input: Float64Array
    forget: Float64Array
    output: Float64Array
    content: Float64Array       // candidate content g
}

export interface LstmStep extends Cell {
    scores: Float64Array
}

// Applies the gates, given their stacked inputs z = W x + U h + b.
export const cell = (z: Float64Array, before: Float64Array): Cell => {
    const n = before.length
    const input = z.slice(0, n).map(sigmoid)
    const forget = z.slice(n, 2 * n).map(sigmoid)
    const content = z.slice(2 * n, 3 * n).map(Math.tanh)
    const output = z.slice(3 * n).map(sigmoid)
    const c = before.map((v, i) => forget[i] * v + input[i] * content[i])
    return {h: c.map((v, i) => output[i] * Math.tanh(v)), c, before, input, forget, output, content}
}

export const run = (w: Weights, tokens: number[], known: LstmStep[] = []): LstmStep[] => {
    const n = w.tensors.U.shape[1]
    const steps = known.slice(0, tokens.length)
    let h: Float64Array = steps.at(-1)?.h ?? new Float64Array(n)
    let c: Float64Array = steps.at(-1)?.c ?? new Float64Array(n)
    for (const token of tokens.slice(steps.length)) {
        const next = cell(drive(w, token, h), c)
        h = next.h
        c = next.c
        steps.push({...next, scores: read(w, h)})
    }
    return steps
}

// Norm of the gradient of -log p(target) with respect to the cell state c_t at every step t.
export const gradientNorms = (w: Weights, steps: LstmStep[], target: number): number[] => {
    const n = steps[0].h.length
    let dh = lossGradient(w, steps[steps.length - 1].scores, target)
    let dc: Float64Array = new Float64Array(n)
    const out: number[] = []
    for (let t = steps.length - 1; t >= 0; t--) {
        const {c, before, input: i, forget: f, output: o, content: g} = steps[t]
        const back = new Float64Array(4 * n)
        for (let k = 0; k < n; k++) {
            const y = Math.tanh(c[k])
            dc[k] += dh[k] * o[k] * (1 - y * y)
            back[k] = dc[k] * g[k] * i[k] * (1 - i[k])
            back[n + k] = dc[k] * before[k] * f[k] * (1 - f[k])
            back[2 * n + k] = dc[k] * i[k] * (1 - g[k] * g[k])
            back[3 * n + k] = dh[k] * y * o[k] * (1 - o[k])
        }
        out.unshift(norm(dc))
        dh = timesT(w.tensors.U, back)
        dc = dc.map((v, k) => v * f[k])
    }
    return out
}
