import {logisticLoss, matrix, Matrix} from "./mlp"

// Linear regression and linear classification as maximum likelihood problems.
// Examples are rows of X. A bias is the weight of a column of ones.

// Gaussian elimination with partial pivoting for a small system A w = b.
export const solve = (a: Matrix, b: Float64Array): Float64Array => {
    const n = a.rows
    const m = Array.from({length: n}, (_, r) => [...a.data.subarray(r * n, (r + 1) * n), b[r]])
    for (let c = 0; c < n; c++) {
        let pivot = c
        for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[pivot][c])) pivot = r
        if (m[pivot][c] === 0) throw new Error("singular matrix");
        [m[c], m[pivot]] = [m[pivot], m[c]]
        for (let r = c + 1; r < n; r++) {
            const f = m[r][c] / m[c][c]
            for (let k = c; k <= n; k++) m[r][k] -= f * m[c][k]
        }
    }
    const w = new Float64Array(n)
    for (let r = n - 1; r >= 0; r--) w[r] = m[r].slice(r + 1, n).reduce((sum, v, k) => sum - v * w[r + 1 + k], m[r][n]) / m[r][r]
    return w
}

// Xᵀ X
const gram = ({rows, cols, data}: Matrix): Matrix => {
    const out = matrix(cols, cols)
    for (let r = 0; r < rows; r++) for (let i = 0; i < cols; i++) for (let j = 0; j < cols; j++) {
        out.data[i * cols + j] += data[r * cols + i] * data[r * cols + j]
    }
    return out
}

// Xᵀ v
const pull = ({rows, cols, data}: Matrix, v: Float64Array): Float64Array => {
    const out = new Float64Array(cols)
    for (let r = 0; r < rows; r++) for (let i = 0; i < cols; i++) out[i] += data[r * cols + i] * v[r]
    return out
}

export const scores = ({rows, cols, data}: Matrix, w: ArrayLike<number>): Float64Array =>
    Float64Array.from({length: rows}, (_, r) => {
        let sum = 0
        for (let i = 0; i < cols; i++) sum += data[r * cols + i] * w[i]
        return sum
    })

// Maximum likelihood weights and noise variance of y = X w + Gaussian noise.
export const leastSquares = (x: Matrix, y: Float64Array): {w: Float64Array; variance: number} => {
    const w = solve(gram(x), pull(x, y))      // the normal equations
    return {w, variance: scores(x, w).reduce((sum, v, r) => sum + (y[r] - v) ** 2, 0) / x.rows}
}

// Mean cross-entropy and its gradient. Row k of w holds the weights of class k.
export const softmaxObjective = (w: Matrix, x: Matrix, labels: number[]): {loss: number; grad: Matrix} => {
    const grad = matrix(w.rows, w.cols)
    let loss = 0
    labels.forEach((label, r) => {
        const row = x.data.subarray(r * x.cols, (r + 1) * x.cols)
        const z = scores(w, row)
        // Subtracting the largest score first keeps every exponential in (0, 1].
        const top = Math.max(...z)
        const e = z.map((v) => Math.exp(v - top))
        const sum = e.reduce((s, v) => s + v, 0)
        loss += Math.log(sum) + top - z[label]
        e.forEach((v, k) => {
            const d = v / sum - (k === label ? 1 : 0)       // p - onehot(label)
            row.forEach((u, i) => {
                grad.data[k * w.cols + i] += d * u / x.rows
            })
        })
    })
    return {loss: loss / x.rows, grad}
}

// Mean cross-entropy for labels 0 and 1 plus decay/2 |w|^2, and its gradient.
export const logisticObjective = (w: ArrayLike<number>, x: Matrix, y: Matrix, decay = 0): {loss: number; grad: Float64Array} => {
    const {loss, grad} = logisticLoss(matrix(x.rows, 1, scores(x, w)), y)
    const norm = Array.from(w).reduce((sum, v) => sum + v * v, 0)
    return {loss: loss + 0.5 * decay * norm, grad: pull(x, grad.data).map((g, i) => g + decay * w[i])}
}

// Upper bound on the eigenvalues of the logistic Hessian for two weights, since p (1 - p) <= 1/4.
export const smoothness = (x: Matrix, decay = 0): number => {
    const [a, b, , d] = gram(x).data.map((v) => v / x.rows)
    return ((a + d) / 2 + Math.hypot((a - d) / 2, b)) / 4 + decay
}

export interface Step {
    w: Float64Array
    loss: number
    grad: Float64Array
}

// Gradient descent on the logistic objective: element t is the state after t steps.
export const descend = (x: Matrix, y: Matrix, start: ArrayLike<number>, rate: number, steps: number, decay = 0): Step[] => {
    const at = (w: Float64Array): Step => ({w, ...logisticObjective(w, x, y, decay)})
    const path = [at(Float64Array.from(start))]
    for (let t = 0; t < steps; t++) {
        const {w, grad} = path[t]
        path.push(at(w.map((v, i) => v - rate * grad[i])))
    }
    return path
}

export const accuracy = (x: Matrix, y: Matrix, w: ArrayLike<number>): number =>
    scores(x, w).reduce((sum, z, r) => sum + ((z > 0) === (y.data[r] > 0.5) ? 1 : 0), 0) / x.rows
