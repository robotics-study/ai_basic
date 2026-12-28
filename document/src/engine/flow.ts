import {keep, rate} from "./diffusion"
import {forward, matrix, Matrix, Params, spec} from "./mlp"
import {Kind, noise, posteriorMean} from "./planar"
import {Weights} from "./weights"

// Flow matching: velocity fields of Gaussian paths and Euler integration.
// Time runs from t = 0 (noise) to t = 1 (data). x_t = alpha(t) x1 + sigma(t) x0, x0 from N(0, I).

export type Velocity = (x: Matrix, t: number) => Matrix

export const NETWORK = spec([3, 64, 64, 2], {activation: "tanh", gain: 1})     // reads the two coordinates and the time

// E[x1 - x0 | x_t = x] of the straight path alpha = t, sigma = 1 - t.
export const linear = (kind: Kind): Velocity => (x, t) => {
    const mean = posteriorMean(kind, x, t, 1 - t).data
    return {...x, data: x.data.map((v, i) => (mean[i] - v) / (1 - t))}
}

// The probability flow equation of the diffusion page, with the time reversed.
export const curved = (kind: Kind): Velocity => (x, t) => {
    const kept = keep(1 - t)
    const root = Math.sqrt(1 - kept)
    const eps = noise(kind, x, Math.sqrt(kept), root).data
    return {...x, data: x.data.map((v, i) => -rate(1 - t) * (eps[i] / root - v) / 2)}
}

export const learned = (params: Params): Velocity => (x, t) => {
    const input = matrix(x.rows, 3)
    for (let i = 0; i < x.rows; i++) input.data.set([x.data[2 * i], x.data[2 * i + 1], t], 3 * i)
    return forward(NETWORK, params, input).z[NETWORK.sizes.length - 1]
}

// Matrices of the network for one mixture, whose names start with the mixture.
export const paramsOf = ({tensors}: Weights, prefix: string): Params => Object.fromEntries(Object.entries(tensors)
    .filter(([name]) => name.startsWith(prefix)).map(([name, {shape, data}]) => [name.slice(prefix.length), matrix(shape[0], shape[1], data)]))

// Euler steps of equal length. The velocity is never evaluated at t = 1.
export const integrate = (velocity: Velocity, x: Matrix, steps: number): Matrix[] => {
    const path = [x]
    for (let n = 0; n < steps; n++) {
        const v = velocity(path[n], n / steps).data
        path.push({...x, data: path[n].data.map((p, i) => p + v[i] / steps)})
    }
    return path
}

// Mean of |x(1) - x(0) - dx/dt|^2 over the points and the time. 0 for straight lines.
export const straightness = (path: Matrix[]): number => {
    const steps = path.length - 1
    const [first, last] = [path[0].data, path[steps].data]
    let sum = 0
    for (let n = 0; n < steps; n++) for (let i = 0; i < first.length; i++) {
        sum += (last[i] - first[i] - (path[n + 1].data[i] - path[n].data[i]) * steps) ** 2
    }
    return sum / (steps * path[0].rows)
}
