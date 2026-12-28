import {paramsOf} from "./flow"
import {forward, matrix, Matrix, Params, spec, Trace} from "./mlp"
import {Weights} from "./weights"

// Variational autoencoder for 28x28 binary images with a Gaussian encoder.
//     x -> encoder -> mean, log-variance -> z = mean + std * eps -> decoder -> logit of every pixel

export interface Vae {
    enc: Params
    dec: Params
}

export const load = (w: Weights): Vae => ({enc: paramsOf(w, "enc."), dec: paramsOf(w, "dec.")})

const layers = (p: Params): number[] => [p.W1.cols, p.W1.rows, p.W2.rows, p.W3.rows]
const run = (p: Params, x: Matrix): Trace => forward(spec(layers(p), {activation: "tanh"}), p, x)

// Last hidden units of one of the two networks for one input.
export const hiddenUnits = (p: Params, x: ArrayLike<number>): Float64Array => run(p, matrix(1, x.length, x)).a[2].data

// Mean and log-variance of q(z | x) for one image.
export const encode = ({enc}: Vae, x: ArrayLike<number>): {mean: Float64Array; logvar: Float64Array} => {
    const {data} = run(enc, matrix(1, x.length, x)).z[3]
    return {mean: data.slice(0, data.length / 2), logvar: data.slice(data.length / 2)}
}

export const decode = ({dec}: Vae, z: Matrix): Matrix => run(dec, z).z[3]

export const sigmoid = (v: number): number => 1 / (1 + Math.exp(-v))

// log p(x | z) of independent binary pixels, one sum per row of logits.
export const logLikelihood = (logits: Matrix, x: ArrayLike<number>): Float64Array => {
    const out = new Float64Array(logits.rows)
    for (let r = 0, i = 0; r < logits.rows; r++) for (let c = 0; c < logits.cols; c++, i++) {
        const v = logits.data[i]
        // log(1 + exp(v)) without overflow
        out[r] += x[c] * v - Math.max(v, 0) - Math.log1p(Math.exp(-Math.abs(v)))
    }
    return out
}

// KL(N(mean, var) || N(0, 1)) of every latent dimension.
export const gaussianKl = (mean: Float64Array, logvar: Float64Array): Float64Array =>
    mean.map((m, i) => (m * m + Math.exp(logvar[i]) - 1 - logvar[i]) / 2)

export interface Bound {
    reconstruction: number      // E_q[log p(x | z)]
    kl: number                  // KL(q(z | x) || p(z))
    elbo: number
}

const [EDGE, CELL] = [4, 0.04]          // grid over the prior for a latent space of two dimensions

// The decoder on the grid, reduced to what the likelihood of any image needs.
export interface Table {
    hidden: Float32Array        // last hidden units, one row per grid point
    base: Float64Array          // log prior + log cell area - sum over log(1 + exp(logit))
}

// Points of a square grid, row by row.
const square = (reach: number, cell: number): Matrix => {
    const n = Math.round(2 * reach / cell) + 1
    return matrix(n * n, 2, Array.from({length: 2 * n * n}, (_, i) => (i % 2 ? Math.floor(i / 2 / n) : (i >> 1) % n) * cell - reach))
}

// The generator pauses after a third of a row, so that a page can spread the work over frames.
export function* tabulate({dec}: Vae): Generator<void, Table> {
    const z = square(EDGE, CELL)
    const [part, width] = [Math.sqrt(z.rows) / 3, dec.W3.cols]       // 201 points in a row
    const table = {hidden: new Float32Array(z.rows * width), base: new Float64Array(z.rows)}
    for (let r = 0; r < z.rows; r += part) {
        const t = run(dec, {rows: part, cols: 2, data: z.data.slice(2 * r, 2 * (r + part))})
        table.hidden.set(t.a[2].data, r * width)
        for (let i = 0; i < part; i++) {
            const [a, b] = [z.data[2 * (r + i)], z.data[2 * (r + i) + 1]]
            let sum = -(a * a + b * b) / 2 - Math.log(2 * Math.PI) + 2 * Math.log(CELL)
            for (let c = 0, at = i * 784; c < 784; c++, at++) {
                const v = t.z[3].data[at]
                sum -= Math.max(v, 0) + Math.log1p(Math.exp(-Math.abs(v)))
            }
            table.base[r + i] = sum
        }
        yield
    }
    return table
}

// log p(x) by summation of p(z) p(x | z) over the grid.
//
// The logits are linear in the last hidden units, so one image costs one product per unit.
export const logEvidence = ({dec: {W3, b3}}: Vae, {hidden, base}: Table, x: ArrayLike<number>): number => {
    const pull = new Float64Array(W3.cols)
    let bias = 0
    for (let r = 0; r < W3.rows; r++) {
        if (!x[r]) continue
        bias += b3.data[r] * x[r]
        for (let c = 0; c < W3.cols; c++) pull[c] += W3.data[r * W3.cols + c] * x[r]
    }
    const joint = base.map((b, i) => {
        let sum = b + bias
        for (let c = 0, at = i * W3.cols; c < W3.cols; c++, at++) sum += hidden[at] * pull[c]
        return sum
    })
    const top = joint.reduce((a, b) => Math.max(a, b), -Infinity)
    return top + Math.log(joint.reduce((sum, v) => sum + Math.exp(v - top), 0))
}

// Equally spaced points integrate a smooth function times a Gaussian almost exactly.
const AROUND = square(4.2, 0.6)
const raw = Array.from({length: AROUND.rows}, (_, i) => Math.exp(-(AROUND.data[2 * i] ** 2 + AROUND.data[2 * i + 1] ** 2) / 2))
const WEIGHT = raw.map((w) => w / raw.reduce((a, b) => a + b, 0))

export const bound = (vae: Vae, x: ArrayLike<number>): Bound => {
    const {mean, logvar} = encode(vae, x)
    const z = {...AROUND, data: AROUND.data.map((u, i) => mean[i % 2] + Math.exp(logvar[i % 2] / 2) * u)}
    const reconstruction = logLikelihood(decode(vae, z), x).reduce((sum, f, i) => sum + WEIGHT[i] * f, 0)
    const kl = gaussianKl(mean, logvar).reduce((a, b) => a + b, 0)
    return {reconstruction, kl, elbo: reconstruction - kl}
}

// Density at the points z of the mixture of q(z | x) over the given images.
export const aggregate = (mean: ArrayLike<number>, logvar: ArrayLike<number>, z: Matrix): Float64Array => {
    const count = mean.length / 2
    const out = new Float64Array(z.rows)
    for (let n = 0; n < count; n++) {
        const [v1, v2] = [Math.exp(logvar[2 * n]), Math.exp(logvar[2 * n + 1])]
        const scale = 1 / (2 * Math.PI * Math.sqrt(v1 * v2) * count)
        for (let i = 0; i < z.rows; i++) {
            out[i] += scale * Math.exp(-((z.data[2 * i] - mean[2 * n]) ** 2 / v1 + (z.data[2 * i + 1] - mean[2 * n + 1]) ** 2 / v2) / 2)
        }
    }
    return out
}
