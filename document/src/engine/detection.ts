import {Maps, relu} from "./cnn"
import {conv3} from "./conv"
import {Box, SIZE} from "./shapes"
import {Weights} from "./weights"

// Mirrors python/ai/vision/detection.py.

const LAYERS: Array<[string, number]> = [["c1", 2], ["c2", 1], ["c3", 2], ["c4", 1], ["c5", 1], ["c6", 1], ["c7", 1]]
export const STRIDE = 4
export const CLASSES = 4

export interface Detection {
    kind: number
    score: number
    box: Box
}

export const iou = (a: Box, b: Box): number => {
    const shared = Math.max(Math.min(a[2], b[2]) - Math.max(a[0], b[0]), 0) * Math.max(Math.min(a[3], b[3]) - Math.max(a[1], b[1]), 0)
    const area = (c: Box) => (c[2] - c[0]) * (c[3] - c[1])
    return shared / (area(a) + area(b) - shared)
}

// Keep a box unless a better one of the same class overlaps it by more than the threshold.
export const nms = <D extends Detection>(found: D[], threshold: number): D[] => {
    const kept: D[] = []
    for (const d of [...found].sort((a, b) => b.score - a.score)) {
        if (kept.every((k) => k.kind !== d.kind || iou(k.box, d.box) <= threshold)) kept.push(d)
    }
    return kept
}

// Focal loss of the score x for the label y in {0, 1}, and its derivative by x.
export const focal = (x: number, y: number, gamma: number, alpha = 0.5): {loss: number; grad: number} => {
    const sign = 2 * y - 1
    const p = Math.min(Math.max(1 / (1 + Math.exp(-sign * x)), 1e-12), 1 - 1e-12)
    const scale = (y > 0 ? alpha : 1 - alpha) * (1 - p) ** gamma
    return {loss: -scale * Math.log(p), grad: sign * scale * (gamma * p * Math.log(p) + p - 1)}
}

export interface DetectorTrace {
    layers: Record<string, Maps>
    p: Maps                 // probability of every class at every location
    d: Maps                 // distances to the left, top, right and bottom side
}

export const forward = ({tensors: w}: Weights, image: Float64Array): DetectorTrace => {
    let x: Maps = {maps: 3, size: SIZE, data: image}
    const layers: Record<string, Maps> = {}
    for (const [name, stride] of LAYERS) layers[name] = x = relu(conv3(x, w[`${name}.w`], w[`${name}.b`], stride))
    const head = conv3(x, w["head.w"], w["head.b"])
    const cut = CLASSES * head.size ** 2
    return {
        layers,
        p: {maps: CLASSES, size: head.size, data: head.data.slice(0, cut).map((v) => 1 / (1 + Math.exp(-v)))},
        d: {maps: 4, size: head.size, data: head.data.slice(cut).map((v) => STRIDE * Math.exp(Math.min(v, 4)))},
    }
}

export interface Located extends Detection {
    row: number
    col: number
}

export const boxAt = ({d}: DetectorTrace, row: number, col: number): Box => {
    const [x, y] = [STRIDE * (col + 0.5), STRIDE * (row + 0.5)]
    const side = (m: number) => d.data[(m * d.size + row) * d.size + col]
    return [x - side(0), y - side(1), x + side(2), y + side(3)]
}

// One box per location and class whose probability reaches the threshold.
export const decode = (trace: DetectorTrace, threshold: number): Located[] => {
    const {p} = trace
    const n = p.size
    const out: Located[] = []
    p.data.forEach((score, i) => {
        if (score < threshold) return
        const [row, col] = [Math.floor(i / n) % n, i % n]
        out.push({kind: Math.floor(i / n / n), score, box: boxAt(trace, row, col), row, col})
    })
    return out
}

// Column of every row in the assignment of least total cost (rows <= columns). The potentials u, v
// keep every reduced cost c - u - v nonnegative, and 0 on assigned pairs, which proves optimality.
export const hungarian = (cost: number[][]): number[] => {
    const [n, m] = [cost.length, cost[0]?.length ?? 0]
    const [u, v] = [new Float64Array(n + 1), new Float64Array(m + 1)]
    const rowOf = new Int32Array(m + 1)                 // 0 means free; rows and columns count from 1
    for (let i = 1; i <= n; i++) {
        rowOf[0] = i
        let j = 0
        const distance = new Float64Array(m + 1).fill(Infinity)
        const previous = new Int32Array(m + 1)
        const done = new Uint8Array(m + 1)
        while (rowOf[j]) {
            done[j] = 1
            const row = rowOf[j]
            let nearest = 0
            let step = Infinity
            for (let k = 1; k <= m; k++) {
                if (done[k]) continue
                const reduced = cost[row - 1][k - 1] - u[row] - v[k]
                if (reduced < distance[k]) {
                    distance[k] = reduced
                    previous[k] = j
                }
                if (distance[k] < step) {
                    step = distance[k]
                    nearest = k
                }
            }
            for (let k = 0; k <= m; k++) {
                if (done[k]) {
                    u[rowOf[k]] += step
                    v[k] -= step
                } else distance[k] -= step
            }
            j = nearest
        }
        while (j) {                                     // shift the assignments along the path
            rowOf[j] = rowOf[previous[j]]
            j = previous[j]
        }
    }
    const columns = Array<number>(n).fill(-1)
    for (let j = 1; j <= m; j++) if (rowOf[j]) columns[rowOf[j] - 1] = j - 1
    return columns
}

// Prediction assigned to every true object: cost - probability - IoU.
export const match = (found: Detection[], truth: Detection[]): number[] =>
    hungarian(truth.map((t) => found.map((d) => -(d.kind === t.kind ? d.score : 0) - iou(d.box, t.box))))

export interface Curve {
    recall: number[]
    precision: number[]
}

// Recall and precision after each detection of one class, over all images, best first.
export const curve = (found: Detection[][], truth: Detection[][], kind: number, threshold: number): Curve => {
    const ranked = found.flatMap((ds, i) => ds.filter((d) => d.kind === kind).map((d) => ({d, i}))).sort((a, b) => b.d.score - a.d.score)
    const free = truth.map((ts) => ts.filter((t) => t.kind === kind).map((t) => t.box))
    const total = Math.max(free.reduce((n, boxes) => n + boxes.length, 0), 1)
    let hits = 0
    const out: Curve = {recall: [], precision: []}
    ranked.forEach(({d, i}, n) => {
        const overlap = free[i].map((b) => iou(d.box, b))
        const best = overlap.indexOf(Math.max(...overlap))
        if (overlap[best] >= threshold) {
            hits++
            free[i].splice(best, 1)
        }
        out.recall.push(hits / total)
        out.precision.push(hits / (n + 1))
    })
    return out
}

// Area under the interpolated curve p(r) = largest precision at a recall of at least r.
export const averagePrecision = ({recall, precision}: Curve): number => {
    let [area, best] = [0, 0]
    for (let i = recall.length - 1; i >= 0; i--) {
        best = Math.max(best, precision[i])
        area += (recall[i] - (recall[i - 1] ?? 0)) * best
    }
    return area
}

export const meanAp = (found: Detection[][], truth: Detection[][], threshold: number): number => {
    const present = [...new Set(truth.flat().map((t) => t.kind))]
    return present.reduce((sum, k) => sum + averagePrecision(curve(found, truth, k, threshold)), 0) / Math.max(present.length, 1)
}
