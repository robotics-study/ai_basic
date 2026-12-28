import {times} from "./rnn"
import {stack, Stack} from "./stack"
import {norm, plus, row} from "./transformer"
import {Tensor, Weights} from "./weights"

// Mirrors python/ai/vision/vit.py for square images with side * side pixels.

// Patches in reading order, each flattened as channel, row, column.
export const patches = (image: ArrayLike<number>, side: number, size: number): Float64Array[] => {
    const grid = side / size
    const channels = image.length / (side * side)
    return Array.from({length: grid * grid}, (_, p) => {
        const [top, left] = [Math.floor(p / grid) * size, p % grid * size]
        return Float64Array.from({length: channels * size * size}, (_, i) => {
            const [c, r] = [Math.floor(i / (size * size)), Math.floor(i / size) % size]
            return image[(c * side + top + r) * side + left + i % size]
        })
    })
}

// The image with these patches, the inverse of patches.
export const assemble = (rows: Float64Array[], side: number, size: number): Float64Array => {
    const grid = side / size
    const out = new Float64Array(rows.length * rows[0].length)
    rows.forEach((values, p) => values.forEach((v, i) => {
        const [c, r] = [Math.floor(i / (size * size)), Math.floor(i / size) % size]
        out[(c * side + Math.floor(p / grid) * size + r) * side + p % grid * size + i % size] = v
    }))
    return out
}

// The stream after each block and the attention weights. Row 0 is the class token.
export const encode = (t: Record<string, Tensor>, image: ArrayLike<number>, side: number, size: number, heads: number, prefix = ""): Stack => {
    const project = (x: Float64Array) => plus(times(t[`${prefix}patch`], x), t[`${prefix}patch.b`].data)
    const rows = [Float64Array.from(t[`${prefix}cls`].data), ...patches(image, side, size).map(project)]
    return stack(t, rows.map((r, i) => plus(r, row(t[`${prefix}position`], i))), heads, prefix, false)
}

export const forward = ({tensors: t, about}: Weights, image: ArrayLike<number>, side: number): Stack & {scores: Float64Array} => {
    const {stream, weights} = encode(t, image, side, Number(about.patch), Number(about.heads))
    return {stream, weights, scores: plus(times(t.V, norm(stream[stream.length - 1][0], t["n.g"], t["n.b"])), t.c.data)}
}

// Position i of the sequence receives the embedding that belonged to patch order[i].
export const permutePositions = (w: Weights, order: number[]): Weights => {
    const {shape} = w.tensors.position
    const rows = [0, ...order.map((i) => 1 + i)].map((i) => row(w.tensors.position, i))
    const data = new Float32Array(shape[0] * shape[1])
    rows.forEach((r, i) => data.set(r, i * shape[1]))
    return {...w, tensors: {...w.tensors, position: {shape, data}}}
}

// Multiplications of one attention layer: those of Q, K, V, O, and those among tokens.
// With a window, every token reads only the window * window tokens of its own window.
export const attentionCost = (tokens: number, width: number, window?: number): [number, number] =>
    [4 * tokens * width ** 2, 2 * tokens * (window === undefined ? tokens : window * window) * width]
