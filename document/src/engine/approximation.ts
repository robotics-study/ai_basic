import {backward, forward, init, logisticLoss, matrix, Matrix, Params, Spec, spec} from "./mlp"
import {Kind, Points, sample} from "./points"
import {Rng} from "./rng"

// What a network of rectified linear units can represent, and what gradient descent finds.

// bias + sum_i weights[i] max(0, x - knots[i]), one hidden layer with one input.
export interface ReluSum {
    bias: number
    knots: number[]
    weights: number[]
}

export const evaluate = ({bias, knots, weights}: ReluSum, x: number): number =>
    knots.reduce((sum, knot, i) => sum + weights[i] * Math.max(0, x - knot), bias)

// The network with n units that equals f at the n + 1 points i/n of [0, 1].
export const interpolate = (f: (x: number) => number, units: number): ReluSum => {
    const values = Array.from({length: units + 1}, (_, i) => f(i / units))
    const slopes = values.slice(1).map((v, i) => (v - values[i]) * units)
    // Each unit changes the slope at its knot by the difference of two neighboring slopes.
    return {bias: values[0], knots: slopes.map((_, i) => i / units), weights: slopes.map((s, i) => s - (slopes[i - 1] ?? 0))}
}

// depth hidden layers of 2 units that compute the tent map composed with itself.
// On [0, 1] the tent map is 2 max(0, x) - 4 max(0, x - 1/2): it rises from 0 to 1 and falls
// back to 0. The network has 2^depth linear pieces.
export const sawtooth = (depth: number): {spec: Spec; params: Params} => {
    const params: Params = {}
    for (let l = 1; l <= depth; l++) {
        params[`W${l}`] = l === 1 ? matrix(2, 1, [1, 1]) : matrix(2, 2, [2, -4, 2, -4])
        params[`b${l}`] = matrix(1, 2, [0, -0.5])
    }
    params[`W${depth + 1}`] = matrix(1, 2, [2, -4])
    params[`b${depth + 1}`] = matrix(1, 1)
    return {spec: spec([1, ...Array<number>(depth).fill(2), 1]), params}
}

// Number of different sets of active units among the given inputs.
// The network is affine on every set of inputs that share a pattern.
export const patterns = (s: Spec, params: Params, x: Matrix): number => {
    const hidden = forward(s, params, x).z.slice(1, -1)
    const seen = new Set<string>()
    for (let r = 0; r < x.rows; r++) {
        seen.add(hidden.map(({cols, data}) => Array.from(data.subarray(r * cols, (r + 1) * cols), (z) => (z > 0 ? 1 : 0)).join("")).join("|"))
    }
    return seen.size
}

export interface Fit {
    params: Params
    step: number
    loss: number
    accuracy: number
}

const measure = (s: Spec, params: Params, {x, y}: Points, step: number): Fit => {
    const out = forward(s, params, x).z[s.sizes.length - 1]
    const hits = out.data.reduce((sum, z, r) => sum + ((z > 0) === (y.data[r] > 0.5) ? 1 : 0), 0)
    return {params, step, loss: logisticLoss(out, y).loss, accuracy: hits / x.rows}
}

export const start = (s: Spec, points: Points, seed: number): Fit => measure(s, init(s, new Rng(seed)), points, 0)

// Gradient descent on the mean cross-entropy of all points. The browser calls it with a few
// steps per frame, and the result does not depend on how the steps are divided.
export const advance = (s: Spec, points: Points, from: Fit, rate: number, steps: number): Fit => {
    let {params} = from
    for (let t = 0; t < steps; t++) {
        const trace = forward(s, params, points.x)
        const {grad} = logisticLoss(trace.z[s.sizes.length - 1], points.y)
        const {grads} = backward(s, params, trace, grad)
        params = Object.fromEntries(Object.entries(params).map(([name, p]) => [name, {...p, data: p.data.map((v, i) => v - rate * grads[name].data[i])}]))
    }
    return measure(s, params, points, from.step + steps)
}

export const POINTS = 120

export const problem = (kind: Kind): Points => sample(kind, POINTS, 1)
