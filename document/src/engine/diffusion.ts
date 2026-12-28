import {Rng} from "./rng"

// Diffusion with the variance-preserving process: marginals, samplers, guidance.
// Time runs from t = 0 (data) to t = 1 (noise). x_t = sqrt(ab) x_0 + sqrt(1 - ab) eps, ab = keep(t).

type Values = Float64Array
export type Noise = (x: Values, t: number) => Values        // predicted noise for the points x at the time t

export const BETA = [0.1, 20]                               // rate of the noise at t = 0 and t = 1

// beta(t) of the forward equation dx = -beta x dt / 2 + sqrt(beta) dW.
export const rate = (t: number): number => BETA[0] + (BETA[1] - BETA[0]) * t

// Share of the variance that comes from the data, exp(-integral of beta).
export const keep = (t: number): number => Math.exp(-BETA[0] * t - (BETA[1] - BETA[0]) * t * t / 2)

// The closed-form marginal: any noise level in one jump.
export const diffuse = (x0: Values, eps: Values, t: number): Values => {
    const [a, s] = [Math.sqrt(keep(t)), Math.sqrt(1 - keep(t))]
    return x0.map((v, i) => a * v + s * eps[i])
}

// Estimate of the data from the noisy point and the predicted noise.
export const clean = (x: Values, eps: Values, t: number): Values => {
    const [a, s] = [Math.sqrt(keep(t)), Math.sqrt(1 - keep(t))]
    return x.map((v, i) => (v - s * eps[i]) / a)
}

// Classifier-free guidance. w = 0 is the conditional model.
export const guided = (conditional: Values, unconditional: Values, w: number): Values =>
    conditional.map((v, i) => (1 + w) * v - w * unconditional[i])

// Standard deviation of x_s given x_t and x_0 for s < t.
export const posteriorStd = (t: number, s: number): number => {
    const [a, b] = [keep(t), keep(s)]
    return Math.sqrt((1 - b) / (1 - a) * (1 - a / b))
}

// Factor of |eps - predicted eps|^2 in the term of the bound between the times s < t.
export const boundWeight = (t: number, s: number): number => {
    const ratio = (u: number) => keep(u) / (1 - keep(u))
    return (ratio(s) / ratio(t) - 1) / 2
}

// One step of Song et al. from t to s < t. eta = 0 is DDIM, eta = 1 ancestral sampling.
export const step = (x: Values, eps: Values, t: number, s: number, eta: number, z?: Values): Values => {
    const sigma = eta * posteriorStd(t, s)
    const [a, toward] = [Math.sqrt(keep(s)), Math.sqrt(Math.max(1 - keep(s) - sigma * sigma, 0))]
    const x0 = clean(x, eps, t)
    return x0.map((v, i) => a * v + toward * eps[i] + (z ? sigma * z[i] : 0))
}

// Euler step of the probability flow equation dx/dt = beta (eps / sqrt(1 - ab) - x) / 2.
export const euler = (x: Values, eps: Values, t: number, s: number): Values => {
    const [scale, root] = [(s - t) * rate(t) / 2, Math.sqrt(1 - keep(t))]
    return x.map((v, i) => v + scale * (eps[i] / root - v))
}

// Equally spaced times from 1 down to `last`.
export const times = (steps: number, last = 0): number[] => Array.from({length: steps + 1}, (_, i) => 1 + (last - 1) * i / steps)

// All states between the noise x at t = 1 and the sample at t = last.
export const sample = (noise: Noise, x: Values, steps: number, eta: number, rng: Rng, last = 0): Values[] => {
    const path = [x]
    const ts = times(steps, last)
    for (let i = 0; i < steps; i++) {
        const z = eta > 0 ? rng.normals(x.length) : undefined
        path.push(step(path[i], noise(path[i], ts[i]), ts[i], ts[i + 1], eta, z))
    }
    return path
}
