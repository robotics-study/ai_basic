import {Rng} from "./rng"

// Multilayer perceptron with explicit gradients: optional normalization and residual connections.
// Layer l = 1, ..., L reads a[l-1] and computes z[l]. Every layer but the last then applies the
// normalization and the activation function to z[l], which gives a[l]. Examples are rows.

export interface Matrix {
    rows: number
    cols: number
    data: Float64Array      // row by row
}

export type Params = Record<string, Matrix>
export type Activation = "relu" | "tanh" | "identity"
export type Norm = "none" | "batch" | "layer"

export interface Spec {
    sizes: number[]         // units of the input, of every hidden layer, of the output
    activation: Activation
    gain: number            // Var(w) = gain / number of inputs of the unit
    norm: Norm
    residual: boolean       // z[l] = z[l-1] + W[l] a[l-1] + b[l] between equal widths
}

export interface Trace {
    z: Matrix[]             // z[0] = a[0] = the input
    a: Matrix[]
    standard: Matrix[]      // z after standardization, before scale and shift
    center: Matrix[]        // statistics used by the normalization of each layer
    width: Matrix[]
}

export const EPSILON = 1e-5

export const spec = (sizes: number[], options: Partial<Omit<Spec, "sizes">> = {}): Spec =>
    ({sizes, activation: "relu", gain: 2, norm: "none", residual: false, ...options})

export const matrix = (rows: number, cols: number, data: ArrayLike<number> = new Float64Array(rows * cols)): Matrix =>
    ({rows, cols, data: Float64Array.from(data)})

const filled = (rows: number, cols: number, v: number): Matrix => ({rows, cols, data: new Float64Array(rows * cols).fill(v)})

const NONE = filled(1, 1, 0)

export const skips = ({sizes, residual}: Spec, layer: number): boolean => residual && layer > 1 && sizes[layer] === sizes[layer - 1]

export const init = (s: Spec, rng: Rng): Params => {
    const params: Params = {}
    const depth = s.sizes.length - 1
    for (let l = 1; l <= depth; l++) {
        const [n, m] = [s.sizes[l - 1], s.sizes[l]]
        const scale = Math.sqrt(s.gain / n)
        params[`W${l}`] = {rows: m, cols: n, data: rng.normals(m * n).map((v) => v * scale)}
        params[`b${l}`] = filled(1, m, 0)
        if (s.norm !== "none" && l < depth) {
            params[`gamma${l}`] = filled(1, m, 1)
            params[`beta${l}`] = filled(1, m, 0)
        }
    }
    return params
}

const activate = (kind: Activation, z: number): number => (kind === "relu" ? Math.max(z, 0) : kind === "tanh" ? Math.tanh(z) : z)
const slope = (kind: Activation, z: number): number => (kind === "relu" ? (z > 0 ? 1 : 0) : kind === "tanh" ? 1 - Math.tanh(z) ** 2 : 1)

// a Wᵀ + b
const affine = (a: Matrix, w: Matrix, b: Matrix): Matrix => {
    const out = matrix(a.rows, w.rows)
    for (let r = 0; r < a.rows; r++) for (let i = 0; i < w.rows; i++) {
        let sum = b.data[i]
        for (let j = 0, p = r * a.cols, q = i * w.cols; j < w.cols; j++) sum += a.data[p + j] * w.data[q + j]
        out.data[r * w.rows + i] = sum
    }
    return out
}

type Entry = (i: number, unit: number, row: number) => number

const each = ({rows, cols}: Matrix, f: Entry): Matrix => {
    const out = matrix(rows, cols)
    for (let r = 0, i = 0; r < rows; r++) for (let c = 0; c < cols; c++, i++) out.data[i] = f(i, c, r)
    return out
}

// Mean over the batch for each unit, or over the units for each example.
const average = ({rows, cols}: Matrix, norm: Norm, f: Entry): Matrix => {
    const batch = norm === "batch"
    const out = batch ? matrix(1, cols) : matrix(rows, 1)
    for (let r = 0, i = 0; r < rows; r++) for (let c = 0; c < cols; c++, i++) out.data[batch ? c : r] += f(i, c, r) / (batch ? rows : cols)
    return out
}

// `fixed` supplies stored batch statistics, as batch normalization needs at test time.
export const forward = (s: Spec, params: Params, x: Matrix, fixed?: Trace): Trace => {
    const t: Trace = {z: [x], a: [x], standard: [x], center: [NONE], width: [NONE]}
    const depth = s.sizes.length - 1
    const batch = s.norm === "batch"
    for (let l = 1; l <= depth; l++) {
        const z = affine(t.a[l - 1], params[`W${l}`], params[`b${l}`])
        if (skips(s, l)) t.z[l - 1].data.forEach((v, i) => {
            z.data[i] += v
        })
        t.z.push(z)
        if (l === depth) break
        let [center, width, standard, shown] = [NONE, NONE, z, z]
        if (s.norm !== "none") {
            const mean = average(z, s.norm, (i) => z.data[i])
            const variance = average(z, s.norm, (i, u, r) => (z.data[i] - mean.data[batch ? u : r]) ** 2)
            const [m, w] = fixed && batch ? [fixed.center[l], fixed.width[l]]
                : [mean, {...variance, data: variance.data.map((v) => Math.sqrt(v + EPSILON))}]
            const [gamma, beta] = [params[`gamma${l}`].data, params[`beta${l}`].data]
            const scaled = each(z, (i, u, r) => (z.data[i] - m.data[batch ? u : r]) / w.data[batch ? u : r]);
            [center, width, standard] = [m, w, scaled]
            shown = each(z, (i, u) => scaled.data[i] * gamma[u] + beta[u])
        }
        t.center.push(center)
        t.width.push(width)
        t.standard.push(standard)
        t.a.push({...shown, data: shown.data.map((v) => activate(s.activation, v))})
    }
    return t
}

// Gradients of all parameters, and delta[l] = dL/dz[l]. delta[0] is dL/dx.
export const backward = (s: Spec, params: Params, t: Trace, dOut: Matrix): {grads: Params; delta: Matrix[]} => {
    const grads: Params = {}
    const delta = [dOut]
    const batch = s.norm === "batch"
    for (let l = s.sizes.length - 1; l > 0; l--) {
        const d = delta[0]
        const [w, a] = [params[`W${l}`], t.a[l - 1]]
        const [dw, db, raw] = [matrix(w.rows, w.cols), matrix(1, w.rows), matrix(d.rows, w.cols)]
        for (let r = 0; r < d.rows; r++) for (let i = 0; i < w.rows; i++) {
            const v = d.data[r * w.rows + i]
            db.data[i] += v
            for (let j = 0, p = r * w.cols, q = i * w.cols; j < w.cols; j++) {
                dw.data[q + j] += v * a.data[p + j]
                raw.data[p + j] += v * w.data[q + j]
            }
        }
        grads[`W${l}`] = dw
        grads[`b${l}`] = db
        let down = raw
        if (l > 1) {
            const z = t.standard[l - 1].data
            if (s.norm === "none") down = each(raw, (i) => raw.data[i] * slope(s.activation, z[i]))
            else {
                const [gamma, beta] = [params[`gamma${l - 1}`].data, params[`beta${l - 1}`].data]
                const g = each(raw, (i, u) => raw.data[i] * slope(s.activation, z[i] * gamma[u] + beta[u]))
                const total = (f: (i: number) => number): Matrix => average(g, "batch", (i) => f(i) * g.rows)
                grads[`gamma${l - 1}`] = total((i) => g.data[i] * z[i])
                grads[`beta${l - 1}`] = total((i) => g.data[i])
                // The statistics depend on z, so two directions are projected out.
                const flat = average(g, s.norm, (i, u) => g.data[i] * gamma[u]).data
                const along = average(g, s.norm, (i, u) => g.data[i] * gamma[u] * z[i]).data
                const width = t.width[l - 1].data
                down = each(g, (i, u, r) => {
                    const k = batch ? u : r
                    return (g.data[i] * gamma[u] - flat[k] - z[i] * along[k]) / width[k]
                })
            }
        }
        const own = down
        delta.unshift(skips(s, l) ? each(own, (i) => own.data[i] + d.data[i]) : own)
    }
    return {grads, delta}
}

export interface Loss {
    loss: number
    grad: Matrix            // derivative by the output of the network
}

// Half the squared error, averaged over the batch.
export const squaredLoss = (out: Matrix, y: Matrix): Loss => {
    const gap = out.data.map((v, i) => v - y.data[i])
    return {loss: gap.reduce((sum, v) => sum + 0.5 * v * v, 0) / out.rows, grad: {...out, data: gap.map((v) => v / out.rows)}}
}

// Cross-entropy of labels 0 and 1 for one logit per example, finite for every logit.
export const logisticLoss = (out: Matrix, y: Matrix): Loss => {
    let loss = 0
    const grad = out.data.map((v, i) => {
        const tail = Math.exp(-Math.abs(v))
        loss += Math.max(v, 0) - v * y.data[i] + Math.log1p(tail)
        return ((v >= 0 ? 1 / (1 + tail) : 1 - 1 / (1 + tail)) - y.data[i]) / out.rows
    })
    return {loss: loss / out.rows, grad: {...out, data: grad}}
}
