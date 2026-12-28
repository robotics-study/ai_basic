import {examples} from "./arm"
import {Matrix, matrix} from "./mlp"
import {transpose} from "./optimization"
import {Rng} from "./rng"

// Linear regression on random features: ridge, minimum-norm and early-stopped solutions.

const FEATURE_SEED = 1_000_000      // keeps the features independent of the data
const SMALL = 1e-10                 // relative size below which a singular value counts as zero

// Weights and bias of p hidden units, one per row. A longer draw starts with a shorter one.
export const randomUnits = (p: number, rng: Rng): Matrix => matrix(p, 3, rng.normals(3 * p))

// Hidden layer with frozen random weights, divided by the square root of its width.
export const features = (x: Matrix, units: Matrix): Matrix => {
    const [p, u] = [units.rows, units.data]
    const out = matrix(x.rows, p)
    const scale = 1 / Math.sqrt(p)
    for (let r = 0; r < x.rows; r++) for (let j = 0; j < p; j++) {
        out.data[r * p + j] = Math.max(x.data[2 * r] * u[3 * j] + x.data[2 * r + 1] * u[3 * j + 1] + u[3 * j + 2], 0) * scale
    }
    return out
}

export interface Decomposition {
    u: Matrix                       // one row per singular value
    s: Float64Array
    v: Matrix                       // one row per singular value
}

const dot = (a: Float64Array, b: Float64Array): number => {
    let sum = 0
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i]
    return sum
}

// One-sided Jacobi method: rotate pairs of rows until all rows are orthogonal.
export const svd = (a: Matrix): Decomposition => {
    if (a.rows > a.cols) {
        const d = svd(transpose(a))
        return {u: d.v, s: d.s, v: d.u}
    }
    const n = a.rows
    const rows = Array.from({length: n}, (_, i) => a.data.slice(i * a.cols, (i + 1) * a.cols))
    const turn = rows.map((_, i) => Float64Array.from({length: n}, (_, j) => (i === j ? 1 : 0)))
    const floor = 1e-28 * dot(a.data, a.data)       // rows this short are rounding errors
    for (let sweep = 0, moved = true; moved && sweep < 60; sweep++) {
        moved = false
        for (let i = 0; i < n - 1; i++) for (let j = i + 1; j < n; j++) {
            const [p, q, r] = [dot(rows[i], rows[i]), dot(rows[j], rows[j]), dot(rows[i], rows[j])]
            if (Math.min(p, q) <= floor || Math.abs(r) <= 1e-14 * Math.sqrt(p * q)) continue
            moved = true
            const zeta = (q - p) / (2 * r)
            const t = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.hypot(1, zeta))
            const c = 1 / Math.sqrt(1 + t * t)
            for (const m of [rows, turn]) {
                const [x, y] = [m[i], m[j]]
                for (let k = 0; k < x.length; k++) [x[k], y[k]] = [c * x[k] - c * t * y[k], c * t * x[k] + c * y[k]]
            }
        }
    }
    const norms = rows.map((row) => Math.sqrt(dot(row, row)))
    const keep = norms.map((_, i) => i).filter((i) => norms[i] > SMALL * Math.max(...norms))
    return {
        s: Float64Array.from(keep, (i) => norms[i]),
        u: matrix(keep.length, n, keep.flatMap((i) => [...turn[i]])),
        v: matrix(keep.length, a.cols, keep.flatMap((i) => [...rows[i]].map((v) => v / norms[i]))),
    }
}

// Share of each singular direction that the ridge solution keeps. 0 gives the minimum norm.
export const ridge = (s: Float64Array, penalty: number): Float64Array => s.map((v) => v * v / (v * v + penalty))

// The same share after gradient descent from zero with learning rate 1 / max(s)^2.
export const stopped = (s: Float64Array, steps: number): Float64Array => {
    const top = Math.max(...s)
    return s.map((v) => 1 - (1 - (v / top) ** 2) ** steps)
}

const times = (a: Matrix, x: Float64Array): Float64Array =>
    Float64Array.from({length: a.rows}, (_, r) => dot(a.data.subarray(r * a.cols, (r + 1) * a.cols), x))

export const solve = ({u, s, v}: Decomposition, y: Float64Array, kept: Float64Array): Float64Array => {
    const w = new Float64Array(v.cols)
    times(u, y).forEach((c, k) => {
        for (let j = 0; j < w.length; j++) w[j] += kept[k] / s[k] * c * v.data[k * v.cols + j]
    })
    return w
}

export interface Problem {
    x: Matrix
    y: Float64Array
    units: Matrix
    d: Decomposition                // of the feature matrix of the training examples
}

export const problem = (seed: number, n: number, p: number, noise: number): Problem => {
    const {x, y} = examples(n, new Rng(seed), noise)
    const units = randomUnits(p, new Rng(FEATURE_SEED + seed))
    return {x, y: y.data, units, d: svd(features(x, units))}
}

export const predict = (units: Matrix, w: Float64Array, x: Matrix): Float64Array => times(features(x, units), w)

export const meanSquare = (a: Float64Array, b: Float64Array): number => a.reduce((sum, v, i) => sum + (v - b[i]) ** 2, 0) / a.length

// Squared bias and variance over the training sets, averaged over the inputs.
export const biasVariance = (predictions: Float64Array[], truth: Float64Array): [number, number] => {
    const mean = truth.map((_, i) => predictions.reduce((sum, p) => sum + p[i], 0) / predictions.length)
    return [meanSquare(mean, truth), predictions.reduce((sum, p) => sum + meanSquare(p, mean), 0) / predictions.length]
}
