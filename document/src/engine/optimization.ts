import {Matrix, matrix, Params} from "./mlp"
import {Rng} from "./rng"

// Update rules for the parameters of a network, and the examples used to compare them.

export type Kind = "sgd" | "momentum" | "adam" | "amsgrad" | "adamw" | "muon"
export type Schedule = "constant" | "linear" | "cosine"

export interface Optimizer {
    kind: Kind
    lr: number
    beta1: number           // also the momentum coefficient of "momentum" and "muon"
    beta2: number
    epsilon: number
    decay: number           // an L2 penalty, except for "adamw" and "muon"
    correct: boolean        // bias correction
    hidden: string[]        // matrices that "muon" orthogonalizes; the rest use AdamW
}

export const optimizer = (kind: Kind, lr: number, options: Partial<Optimizer> = {}): Optimizer =>
    ({kind, lr, beta1: 0.9, beta2: 0.999, epsilon: 1e-8, decay: 0, correct: true, hidden: [], ...options})

export interface State {
    t: number
    m: Params
    v: Params
    top: Params             // largest v so far, for AMSGrad
}

export const start = (): State => ({t: 0, m: {}, v: {}, top: {}})

// Odd polynomial a x + b x^3 + c x^5 of Jordan et al. (2024), applied to every singular value.
const [A, B, C] = [3.4445, -4.775, 2.0315]

const map = (a: Matrix, f: (i: number) => number): Matrix => {
    const data = new Float64Array(a.data.length)
    for (let i = 0; i < data.length; i++) data[i] = f(i)
    return {rows: a.rows, cols: a.cols, data}
}

const product = (a: Matrix, b: Matrix): Matrix => {
    const out = matrix(a.rows, b.cols)
    for (let r = 0; r < a.rows; r++) for (let k = 0; k < a.cols; k++) {
        const v = a.data[r * a.cols + k]
        for (let c = 0, p = r * b.cols, q = k * b.cols; c < b.cols; c++) out.data[p + c] += v * b.data[q + c]
    }
    return out
}

export const transpose = (a: Matrix): Matrix => {
    const out = matrix(a.cols, a.rows)
    for (let r = 0; r < a.rows; r++) for (let c = 0; c < a.cols; c++) out.data[c * a.rows + r] = a.data[r * a.cols + c]
    return out
}

// Newton-Schulz iteration: keeps the singular vectors and moves the singular values near 1.
export const orthogonalize = (m: Matrix, steps = 5): Matrix => {
    // The Gram matrix of the shorter side is the smaller of the two equivalent choices.
    if (m.rows > m.cols) return transpose(orthogonalize(transpose(m), steps))
    const norm = Math.sqrt(m.data.reduce((sum, v) => sum + v * v, 0)) + 1e-12
    let x = map(m, (i) => m.data[i] / norm)
    for (let n = 0; n < steps; n++) {
        const gram = product(x, transpose(x))
        const [last, cube] = [x, product(gram, x)]
        const fifth = product(gram, cube)
        x = map(last, (i) => A * last.data[i] + B * cube.data[i] + C * fifth.data[i])
    }
    return x
}

// New parameters after one step. `state` is updated in place; `scale` is the schedule.
export const step = (opt: Optimizer, params: Params, grads: Params, state: State, scale = 1): Params => {
    const lr = opt.lr * scale
    const {beta1, beta2, epsilon, decay} = opt
    state.t += 1
    const out: Params = {}
    for (const [k, theta] of Object.entries(params)) {
        const x = theta.data
        const apart = opt.kind === "adamw" || opt.kind === "muon"
        const raw = grads[k].data
        const g = decay && !apart ? raw.map((v, i) => v + decay * x[i]) : raw
        if (opt.kind === "sgd") {
            out[k] = map(theta, (i) => x[i] - lr * g[i])
            continue
        }
        const before = state.m[k]?.data ?? new Float64Array(x.length)
        if (opt.kind === "momentum" || (opt.kind === "muon" && opt.hidden.includes(k))) {
            const m = map(theta, (i) => beta1 * before[i] + g[i])
            state.m[k] = m
            if (opt.kind === "momentum") {
                out[k] = map(theta, (i) => x[i] - lr * m.data[i])
                continue
            }
            // Nesterov momentum and the scale 0.2 sqrt(max(rows, columns)) of Liu et al. (2025).
            const move = orthogonalize(map(theta, (i) => g[i] + beta1 * m.data[i]))
            const size = 0.2 * Math.sqrt(Math.max(theta.rows, theta.cols))
            out[k] = map(theta, (i) => x[i] * (1 - lr * decay) - lr * size * move.data[i])
            continue
        }
        const squares = state.v[k]?.data ?? new Float64Array(x.length)
        const m = map(theta, (i) => beta1 * before[i] + (1 - beta1) * g[i])
        const v = map(theta, (i) => beta2 * squares[i] + (1 - beta2) * g[i] * g[i])
        state.m[k] = m
        state.v[k] = v
        let used = v
        if (opt.kind === "amsgrad") {
            const top = state.top[k]?.data ?? new Float64Array(x.length)
            used = map(theta, (i) => Math.max(top[i], v.data[i]))
            state.top[k] = used
        }
        const [c1, c2] = opt.correct ? [1 - beta1 ** state.t, 1 - beta2 ** state.t] : [1, 1]
        const shrink = apart ? 1 - lr * decay : 1
        out[k] = map(theta, (i) => x[i] * shrink - lr * (m.data[i] / c1) / (Math.sqrt(used.data[i] / c2) + epsilon))
    }
    return out
}

// Factor of the learning rate at step t = 0, ..., total - 1.
export const schedule = (kind: Schedule, t: number, total: number, warmup = 0): number => {
    if (t < warmup) return (t + 1) / warmup
    const done = (t - warmup) / Math.max(total - warmup, 1)
    return kind === "constant" ? 1 : kind === "linear" ? 1 - done : 0.5 * (1 + Math.cos(Math.PI * done))
}

// Two-dimensional objectives -----------------------------------------------------------------

export type Point = [number, number]

export interface Surface {
    value: (x: number, y: number) => number
    gradient: (x: number, y: number) => Point
}

// Eigenvalues 1 / kappa and 1 along the axes.
export const quadratic = (kappa: number): Surface => ({
    value: (x, y) => 0.5 * (x * x / kappa + y * y), gradient: (x, y) => [x / kappa, y],
})

// Curved valley with the minimum at (1, 1), after Rosenbrock, with a milder factor 5.
export const VALLEY: Surface = {
    value: (x, y) => 0.25 * ((1 - x) ** 2 + 5 * (y - x * x) ** 2),
    gradient: (x, y) => [0.25 * (-2 * (1 - x) - 20 * x * (y - x * x)), 2.5 * (y - x * x)],
}

// Saddle point at the origin between the minima (-1, 0) and (1, 0).
export const SADDLE: Surface = {
    value: (x, y) => 0.25 * (x * x - 1) ** 2 + 0.5 * y * y, gradient: (x, y) => [x * (x * x - 1), y],
}

// Iterates, ended early if they leave the region |x| < 1000.
export const descend = (opt: Optimizer, surface: Surface, from: Point, steps: number, noise = 0, seed = 0): Point[] => {
    const [rng, state] = [new Rng(seed), start()]
    const path = [from]
    for (let at = from; path.length <= steps && Math.max(Math.abs(at[0]), Math.abs(at[1])) < 1e3; path.push(at)) {
        const g = surface.gradient(...at).map((v) => (noise ? v + noise * rng.normal() : v))
        const {data} = step(opt, {x: matrix(1, 2, at)}, {x: matrix(1, 2, g)}, state).x
        at = [data[0], data[1]]
    }
    return path
}

// Largest modulus of the roots of r^2 - (1 + beta - eta curvature) r + beta.
export const radius = (eta: number, beta: number, curvature: number): number => {
    const half = (1 + beta - eta * curvature) / 2
    const gap = half * half - beta
    return gap < 0 ? Math.sqrt(beta) : Math.abs(half) + Math.sqrt(gap)
}
