import {matrix, Matrix} from "./mlp"
import {Rng} from "./rng"

// Mixtures of isotropic Gaussians in the plane, for which every quantity has a closed form.
// The points stand for the position at which a gripper closes above a table. If x = a x1 + s eps
// with x1 from the mixture and standard Gaussian noise eps, the density of x and E[x1 | x] are exact.

export type Kind = "rim" | "sides" | "objects"

export interface Mixture {
    weight: number[]
    center: Array<[number, number]>
    spread: number                          // standard deviation of every component
}

const ring = (count: number, radius: number) => Array.from({length: count}, (_, i): [number, number] =>
    [radius * Math.cos(2 * Math.PI * i / count), radius * Math.sin(2 * Math.PI * i / count)])

export const MIXTURES: Record<Kind, Mixture> = {
    // Eight grasps on the rim of a bowl.
    rim: {weight: Array(8).fill(1 / 8), center: ring(8, 1.3), spread: 0.08},
    // Two handles of a pot.
    sides: {weight: [0.5, 0.5], center: [[-1.2, 0], [1.2, 0]], spread: 0.12},
    // Three objects that are chosen with different frequency.
    objects: {weight: [0.5, 0.3, 0.2], center: [[-1.1, -0.6], [1.1, -0.8], [0.3, 1.2]], spread: 0.16},
}

export const draw = (kind: Kind, n: number, rng: Rng): Matrix => {
    const {weight, center, spread} = MIXTURES[kind]
    const out = matrix(n, 2)
    for (let i = 0; i < n; i++) {
        const u = rng.uniform()
        let [k, edge] = [0, weight[0]]
        while (k < weight.length - 1 && u >= edge) edge += weight[++k]
        for (const j of [0, 1]) out.data[2 * i + j] = center[k][j] + spread * rng.normal()
    }
    return out
}

export const density = (kind: Kind, x: Matrix, a = 1, s = 0): Float64Array => {
    const {weight, center, spread} = MIXTURES[kind]
    const variance = (a * spread) ** 2 + s * s
    return Float64Array.from({length: x.rows}, (_, i) => center.reduce((sum, [cx, cy], k) =>
        sum + weight[k] * Math.exp(-((x.data[2 * i] - a * cx) ** 2 + (x.data[2 * i + 1] - a * cy) ** 2) / (2 * variance)), 0) / (2 * Math.PI * variance))
}

// E[x1 | a x1 + s eps = x]: the mean of each component, weighted by its responsibility.
export const posteriorMean = (kind: Kind, x: Matrix, a: number, s: number): Matrix => {
    const {weight, center, spread} = MIXTURES[kind]
    const variance = (a * spread) ** 2 + s * s
    const pull = a * spread ** 2 / variance
    const out = matrix(x.rows, 2)
    const logs = new Float64Array(weight.length)
    const base = weight.map(Math.log)
    for (let i = 0; i < x.rows; i++) {
        const [px, py] = [x.data[2 * i], x.data[2 * i + 1]]
        let top = -Infinity
        for (let k = 0; k < logs.length; k++) {
            logs[k] = base[k] - ((px - a * center[k][0]) ** 2 + (py - a * center[k][1]) ** 2) / (2 * variance)
            top = Math.max(top, logs[k])
        }
        let [total, mx, my] = [0, 0, 0]
        for (let k = 0; k < logs.length; k++) {
            const share = Math.exp(logs[k] - top)
            total += share
            mx += share * center[k][0]
            my += share * center[k][1]
        }
        // The part that moves with x is the same for every component.
        out.data[2 * i] = mx / total * (1 - a * pull) + pull * px
        out.data[2 * i + 1] = my / total * (1 - a * pull) + pull * py
    }
    return out
}

// E[eps | x], the prediction with the smallest squared error. The score is -noise / s.
export const noise = (kind: Kind, x: Matrix, a: number, s: number): Matrix => {
    const mean = posteriorMean(kind, x, a, s).data
    return {...x, data: x.data.map((v, i) => (v - a * mean[i]) / s)}
}
