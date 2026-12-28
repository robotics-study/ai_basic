import {forward} from "./cnn"
import {unit} from "./clip"
import {plus} from "./transformer"
import {Rng} from "./rng"
import {times} from "./rnn"
import {softmax, Tensor, Weights} from "./weights"

// Mirrors python/ai/representation/contrastive.py. The rows u[i] and v[i] are unit vectors of two
// views of image i.

const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
    let sum = 0
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i]
    return sum
}
const mean = (values: number[]): number => values.reduce((a, b) => a + b, 0) / values.length
const logSumExp = (values: ArrayLike<number>): number => {
    let top = -Infinity
    for (let i = 0; i < values.length; i++) top = Math.max(top, values[i])
    let sum = 0
    for (let i = 0; i < values.length; i++) sum += Math.exp(values[i] - top)
    return top + Math.log(sum)
}

// Mean of -log p[i][i] with p = softmax(u v^T / temperature), and its gradient for u.
export const infoNce = (u: Float64Array[], v: Float64Array[], temperature: number): {loss: number; grad: Float64Array[]} => {
    const n = u.length
    const p = u.map((a) => softmax(v.map((b) => dot(a, b) / temperature)))
    const grad = p.map((share, i) => {
        const out = new Float64Array(u[0].length)
        v.forEach((b, j) => b.forEach((x, k) => { out[k] += (share[j] - Number(i === j)) * x / (n * temperature) }))
        return out
    })
    return {loss: -mean(p.map((share, i) => Math.log(share[i]))), grad}
}

export const alignment = (u: Float64Array[], v: Float64Array[]): number => mean(u.map((a, i) => a.reduce((s, x, k) => s + (x - v[i][k]) ** 2, 0)))

// log of the mean of exp(-t |u_i - u_j|^2) over i != j. Zero when all points agree.
export const uniformity = (u: Float64Array[], t = 2): number => {
    let sum = 0
    for (let i = 0; i < u.length; i++) for (let j = 0; j < i; j++) sum += Math.exp(-t * (2 - 2 * dot(u[i], u[j])))
    return Math.log(2 * sum / (u.length * (u.length - 1)))
}

// The two terms of the limit of InfoNCE - log N, with the rows of v as the distribution.
export const manyNegatives = (u: Float64Array[], v: Float64Array[], temperature: number): [number, number] => [
    -mean(u.map((a, i) => dot(a, v[i]))) / temperature,
    mean(u.map((a) => logSumExp(v.map((b) => dot(a, b) / temperature)))) - Math.log(v.length),
]

// log N - InfoNCE for correlated Gaussian vectors x, y with the given mutual information. The
// critic is the exact log density ratio. Every batch holds N pairs, and `rows` pairs are used in
// total. `noise` is gaussianNoise(rows, dims), kept by the caller while only the information changes.
export const gaussianNoise = (rows = 1024, dims = 4, seed = 1): Float64Array => new Rng(seed).normals(2 * rows * dims)

export const gaussianBound = (information: number, sizes: number[], noise: Float64Array, dims = 4): number[] => {
    const rows = noise.length / (2 * dims)
    const rest = Math.exp(-2 * information / dims)          // 1 - rho^2
    const rho = Math.sqrt(1 - rest)
    const x = noise.subarray(0, rows * dims)
    const y = x.map((v, i) => rho * v + Math.sqrt(rest) * noise[rows * dims + i])
    return sizes.map((n) => {
        let total = 0
        const critic = new Float64Array(n)
        for (let from = 0; from < rows; from += n) for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                let sum = 0
                for (let k = 0; k < dims; k++) {
                    const b = y[(from + j) * dims + k]
                    const away = b - rho * x[(from + i) * dims + k]
                    sum += b * b / 2 - away * away / (2 * rest)
                }
                critic[j] = sum
            }
            total += critic[i] - logSumExp(critic)
        }
        return Math.log(n) + total / rows
    })
}

export type FlowMode = "both" | "no stop-gradient" | "no predictor"

// Gradient descent on (p w x1 - w x2)^2 / 2 for scalar views x1, x2 = x + noise. x has variance 1
// and the noise variance `spread`. Returns [w, p] before every step.
export const predictorFlow = (w: number, p: number, spread: number, decay: number, mode: FlowMode, steps: number, dt = 0.05): Array<[number, number]> => {
    const a = 1 + spread
    const path: Array<[number, number]> = [[w, p]]
    for (let i = 0; i < steps; i++) {
        const dp = w * w * (p * a - 1)
        const dw = p * w * (p * a - 1) + (mode === "no stop-gradient" ? w * (a - p) : 0)
        const keep = 1 - dt * decay
        w = keep * w - dt * dw
        if (mode !== "no predictor") p = keep * p - dt * dp
        path.push([w, p])
    }
    return path
}

// The unstable and the stable value of p > 0 with a stop-gradient, if they exist.
export const fixedPoints = (spread: number, decay: number): [number, number] | null => {
    const a = 1 + spread
    const inside = 1 - 4 * decay * a
    if (inside < 0) return null
    const root = Math.sqrt(inside)
    return [(1 - root) / (2 * a), (1 + root) / (2 * a)]
}

// The representation h of a digit with 28 x 28 pixels and its projection z on the unit sphere.
export const embed = (tensors: Record<string, Tensor>, prefix: string, image: ArrayLike<number>): {h: Float64Array; z: Float64Array} => {
    const own: Weights = {about: {}, tensors: Object.fromEntries(Object.entries(tensors).filter(([k]) => k.startsWith(prefix)).map(([k, v]) => [k.slice(prefix.length), v]))}
    const t = own.tensors
    const h = forward(own, image).scores.map((v) => Math.max(v, 0))
    const hidden = plus(times(t.g1, h), t["g1.b"].data).map((v) => Math.max(v, 0))
    return {h, z: unit(plus(times(t.g2, hidden), t["g2.b"].data))}
}
