import {matrix, Matrix} from "./mlp"

// Automatic differentiation on matrices: the reverse mode, the forward mode and checkpointing.
//
// Every operation returns a node that stores its value, its parents and two linear maps:
// pull carries an adjoint from the node to its parents (vector-Jacobian product), and
// push carries tangents from the parents to the node (Jacobian-vector product).
// Scalars are 1x1 matrices.
export interface Node {
    name: string
    value: Matrix
    parents: Node[]
    pull: (adjoint: Matrix) => Matrix[]
    push?: (tangents: Matrix[]) => Matrix
}

export const leaf = (value: Matrix | number, name = "input"): Node =>
    ({name, value: typeof value === "number" ? matrix(1, 1, [value]) : value, parents: [], pull: () => []})

const map = (a: Matrix, f: (v: number, i: number) => number): Matrix => ({...a, data: a.data.map(f)})

// Element-wise combination. An axis of size 1 is broadcast.
const zip = (a: Matrix, b: Matrix, f: (x: number, y: number) => number): Matrix => {
    const [rows, cols] = [Math.max(a.rows, b.rows), Math.max(a.cols, b.cols)]
    const fits = (m: Matrix) => (m.rows === rows || m.rows === 1) && (m.cols === cols || m.cols === 1)
    if (!fits(a) || !fits(b)) throw new Error(`shapes ${a.rows}x${a.cols} and ${b.rows}x${b.cols} do not match`)
    const pick = (m: Matrix, r: number, c: number) => m.data[(m.rows === 1 ? 0 : r) * m.cols + (m.cols === 1 ? 0 : c)]
    const out = matrix(rows, cols)
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out.data[r * cols + c] = f(pick(a, r, c), pick(b, r, c))
    return out
}

const plus = (a: Matrix, b: Matrix) => zip(a, b, (x, y) => x + y)
const minus = (a: Matrix, b: Matrix) => zip(a, b, (x, y) => x - y)
const times = (a: Matrix, b: Matrix) => zip(a, b, (x, y) => x * y)
const flip = (a: Matrix): Matrix => {
    const out = matrix(a.cols, a.rows)
    for (let r = 0; r < a.rows; r++) for (let c = 0; c < a.cols; c++) out.data[c * a.rows + r] = a.data[r * a.cols + c]
    return out
}
const product = (a: Matrix, b: Matrix): Matrix => {
    if (a.cols !== b.rows) throw new Error(`shapes ${a.rows}x${a.cols} and ${b.rows}x${b.cols} do not match`)
    const out = matrix(a.rows, b.cols)
    for (let r = 0; r < a.rows; r++) for (let k = 0; k < a.cols; k++) {
        const v = a.data[r * a.cols + k]
        for (let c = 0; c < b.cols; c++) out.data[r * b.cols + c] += v * b.data[k * b.cols + c]
    }
    return out
}
const sum = (a: Matrix): Matrix => matrix(1, 1, [a.data.reduce((s, v) => s + v, 0)])

// A value that was broadcast contributes to several outputs, so its adjoints are summed.
const reduceTo = (grad: Matrix, {rows, cols}: Matrix): Matrix => {
    if (grad.rows === rows && grad.cols === cols) return grad
    const out = matrix(rows, cols)
    for (let r = 0; r < grad.rows; r++) for (let c = 0; c < grad.cols; c++) {
        out.data[(rows === 1 ? 0 : r) * cols + (cols === 1 ? 0 : c)] += grad.data[r * grad.cols + c]
    }
    return out
}

export const add = (a: Node, b: Node): Node => ({
    name: "add", value: plus(a.value, b.value), parents: [a, b],
    pull: (g) => [reduceTo(g, a.value), reduceTo(g, b.value)],
    push: ([s, t]) => plus(s, t),
})

export const sub = (a: Node, b: Node): Node => ({
    name: "sub", value: minus(a.value, b.value), parents: [a, b],
    pull: (g) => [reduceTo(g, a.value), reduceTo(map(g, (v) => -v), b.value)],
    push: ([s, t]) => minus(s, t),
})

// Element-wise product.
export const mul = (a: Node, b: Node): Node => ({
    name: "mul", value: times(a.value, b.value), parents: [a, b],
    pull: (g) => [reduceTo(times(g, b.value), a.value), reduceTo(times(g, a.value), b.value)],
    push: ([s, t]) => plus(times(s, b.value), times(a.value, t)),
})

export const div = (a: Node, b: Node): Node => {
    const over = (x: Matrix, y: Matrix) => zip(x, y, (u, v) => u / v)
    const value = over(a.value, b.value)
    return {
        name: "div", value, parents: [a, b],
        pull: (g) => [reduceTo(over(g, b.value), a.value), reduceTo(over(map(times(g, value), (v) => -v), b.value), b.value)],
        push: ([s, t]) => over(minus(s, times(value, t)), b.value),
    }
}

export const matmul = (a: Node, b: Node): Node => ({
    name: "matmul", value: product(a.value, b.value), parents: [a, b],
    pull: (g) => [product(g, flip(b.value)), product(flip(a.value), g)],
    push: ([s, t]) => plus(product(s, b.value), product(a.value, t)),
})

export const transpose = (a: Node): Node =>
    ({name: "transpose", value: flip(a.value), parents: [a], pull: (g) => [flip(g)], push: ([t]) => flip(t)})

// Sum of all elements, a scalar.
export const total = (a: Node): Node => ({
    name: "total", value: sum(a.value), parents: [a],
    pull: (g) => [map(a.value, () => g.data[0])],
    push: ([t]) => sum(t),
})

// The Jacobian is diagonal, so both modes multiply by the derivative of each element.
const elementwise = (name: string, a: Node, f: (v: number) => number, slope: (v: number, out: number) => number): Node => {
    const value = map(a.value, f)
    const d = map(a.value, (v, i) => slope(v, value.data[i]))
    return {name, value, parents: [a], pull: (g) => [times(g, d)], push: ([t]) => times(t, d)}
}

export const exp = (a: Node): Node => elementwise("exp", a, Math.exp, (_, out) => out)
export const log = (a: Node): Node => elementwise("log", a, Math.log, (v) => 1 / v)
export const sin = (a: Node): Node => elementwise("sin", a, Math.sin, Math.cos)
export const cos = (a: Node): Node => elementwise("cos", a, Math.cos, (v) => -Math.sin(v))
export const tanh = (a: Node): Node => elementwise("tanh", a, Math.tanh, (_, out) => 1 - out * out)
export const relu = (a: Node): Node => elementwise("relu", a, (v) => Math.max(v, 0), (v) => (v > 0 ? 1 : 0))
export const sigmoid = (a: Node): Node => elementwise("sigmoid", a, (v) => {
    // Both branches have a nonpositive exponent, so neither overflows.
    const e = Math.exp(-Math.abs(v))
    return v >= 0 ? 1 / (1 + e) : e / (1 + e)
}, (_, out) => out * (1 - out))

// Mean cross-entropy of the softmax of each row, as one operation.
//
// The derivative with respect to the scores is p - onehot(label), so the logarithm of a
// probability that underflows to 0 never occurs.
export const crossEntropy = (scores: Node, labels: number[]): Node => {
    const {rows, cols, data} = scores.value
    const slope = matrix(rows, cols)
    let loss = 0
    labels.forEach((label, r) => {
        const z = data.subarray(r * cols, (r + 1) * cols)
        const top = Math.max(...z)
        const norm = Math.log(z.reduce((s, v) => s + Math.exp(v - top), 0))
        z.forEach((v, c) => {
            slope.data[r * cols + c] = (Math.exp(v - top - norm) - (c === label ? 1 : 0)) / rows
        })
        loss -= (z[label] - top - norm) / rows
    })
    return {
        name: "crossEntropy", value: matrix(1, 1, [loss]), parents: [scores],
        pull: (g) => [times(g, slope)], push: ([t]) => sum(times(t, slope)),
    }
}

// Every node after its parents. The stack replaces recursion, which fails on deep graphs.
export const evaluationOrder = (output: Node): Node[] => {
    const order: Node[] = []
    const done = new Set<Node>()
    const stack: Array<[Node, boolean]> = [[output, false]]
    for (let top = stack.pop(); top; top = stack.pop()) {
        const [node, expanded] = top
        if (expanded) order.push(node)
        else if (!done.has(node)) {
            done.add(node)
            stack.push([node, true], ...[...node.parents].reverse().map((p): [Node, boolean] => [p, false]))
        }
    }
    return order
}

// Reverse mode: the derivative of the output with respect to every node, in one sweep.
export const adjoints = (output: Node, seed: Matrix = map(output.value, () => 1)): Map<Node, Matrix> => {
    const grad = new Map([[output, seed]])
    for (const node of evaluationOrder(output).reverse()) {
        node.pull(grad.get(node)!).forEach((part, i) => {
            const before = grad.get(node.parents[i])
            grad.set(node.parents[i], before ? plus(before, part) : part)
        })
    }
    return grad
}

// Forward mode: the derivative of every node along one direction of the inputs.
export const tangents = (output: Node, seeds: Map<Node, Matrix>): Map<Node, Matrix> => {
    const dot = new Map<Node, Matrix>()
    for (const node of evaluationOrder(output)) {
        dot.set(node, node.push ? node.push(node.parents.map((p) => dot.get(p)!)) : seeds.get(node) ?? map(node.value, () => 0))
    }
    return dot
}

export interface ChainCost {
    evaluations: number     // number of layer evaluations, including the repeated ones
    stored: number          // largest number of states held at the same time
}

// Gradient of the sum of the last state of a chain, with a checkpoint every few layers.
//
// The first sweep keeps only the input of each segment. The backward sweep evaluates one
// segment again, differentiates it and discards it.
export const chainGradient = (layers: Array<(x: Node) => Node>, x: Matrix, every: number): {grad: Matrix; cost: ChainCost} => {
    const segments = Array.from({length: Math.ceil(layers.length / every)}, (_, i) => layers.slice(i * every, (i + 1) * every))
    const checkpoints: Matrix[] = []
    let state = x
    for (const segment of segments) {
        checkpoints.push(state)
        for (const layer of segment) state = layer(leaf(state)).value
    }
    const cost = {evaluations: layers.length, stored: 0}
    let grad = map(state, () => 1)
    for (const segment of segments.reverse()) {
        const first = leaf(checkpoints[checkpoints.length - 1])
        const last = segment.reduce((node, layer) => layer(node), first)
        cost.evaluations += segment.length
        // The checkpoint of this segment is its first state, so it is counted once.
        cost.stored = Math.max(cost.stored, checkpoints.length + segment.length)
        checkpoints.pop()
        grad = adjoints(last, grad).get(first)!
    }
    return {grad, cost}
}
