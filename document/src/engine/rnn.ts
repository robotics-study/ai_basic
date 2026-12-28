import {softmax, Tensor, Weights} from "./weights"

// y = M x, or y = M^T x.
export const times = (m: Tensor, x: Float64Array): Float64Array => {
    const [rows, cols] = m.shape
    const {data} = m
    const out = new Float64Array(rows)
    for (let i = 0, at = 0; i < rows; i++) {
        let sum = 0
        for (let j = 0; j < cols; j++) sum += data[at++] * x[j]
        out[i] = sum
    }
    return out
}

export const timesT = (m: Tensor, x: Float64Array): Float64Array => {
    const [rows, cols] = m.shape
    const out = new Float64Array(cols)
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) out[j] += m.data[i * cols + j] * x[i]
    return out
}

export const norm = (x: Float64Array): number => Math.sqrt(x.reduce((s, v) => s + v * v, 0))

// W x + U h + b, where x is the one-hot vector of the character.
export const drive = ({tensors: {W, U, b}}: Weights, token: number, h: Float64Array): Float64Array =>
    times(U, h).map((v, i) => v + W.data[i * W.shape[1] + token] + b.data[i])

export const read = ({tensors: {V, c}}: Weights, h: Float64Array): Float64Array =>
    times(V, h).map((v, i) => v + c.data[i])

// d log p(target) / d h at the last step.
export const lossGradient = (w: Weights, scores: Float64Array, target: number): Float64Array =>
    timesT(w.tensors.V, softmax(scores).map((p, i) => (i === target ? 1 : 0) - p))

export interface RnnStep {
    h: Float64Array
    scores: Float64Array
}

// `known` holds the steps already computed for the first tokens, so a longer text only adds steps.
export const run = (w: Weights, tokens: number[], known: RnnStep[] = []): RnnStep[] => {
    const steps = known.slice(0, tokens.length)
    let h: Float64Array = steps.at(-1)?.h ?? new Float64Array(w.tensors.b.shape[0])
    for (const token of tokens.slice(steps.length)) {
        h = drive(w, token, h).map(Math.tanh)
        steps.push({h, scores: read(w, h)})
    }
    return steps
}

// The norm of d log p(target) / d h_t for every step t.
export const gradientNorms = (w: Weights, steps: RnnStep[], target: number): number[] => {
    let grad = lossGradient(w, steps[steps.length - 1].scores, target)
    const out: number[] = []
    for (let t = steps.length - 1; t >= 0; t--) {
        out.unshift(norm(grad))
        const {h} = steps[t]
        grad = timesT(w.tensors.U, grad.map((g, i) => g * (1 - h[i] * h[i])))
    }
    return out
}
