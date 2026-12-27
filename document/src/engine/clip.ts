import {stack, Stack} from "./stack"
import {norm, plus} from "./transformer"
import {times} from "./rnn"
import {SIZE} from "./scenes"
import {Weights} from "./weights"

const PATCH = 8
const GRID = SIZE / PATCH

// 16 rows in reading order, each flattened as channel, row, column like the Python reshape.
export const patches = (image: Float64Array): Float64Array[] =>
    Array.from({length: GRID * GRID}, (_, p) => {
        const [py, px] = [Math.floor(p / GRID), p % GRID]
        const out = new Float64Array(3 * PATCH * PATCH)
        for (let c = 0; c < 3; c++) for (let y = 0; y < PATCH; y++) for (let x = 0; x < PATCH; x++) {
            out[(c * PATCH + y) * PATCH + x] = image[(c * SIZE + py * PATCH + y) * SIZE + px * PATCH + x]
        }
        return out
    })

const rowOf = (data: Float32Array | Float64Array, width: number, i: number) => Float64Array.from(data.subarray(i * width, (i + 1) * width))

export const see = ({tensors: t, about}: Weights, image: Float64Array): Stack => {
    const d = t["v.patch"].shape[0]
    const rows = [Float64Array.from(t["v.cls"].data), ...patches(image).map((x) => plus(times(t["v.patch"], x), t["v.patch.b"].data))]
    return stack(t, rows.map((r, i) => plus(r, rowOf(t["v.position"].data, d, i))), Number(about.heads), "v.", false)
}

export const unit = (x: Float64Array): Float64Array => {
    const length = Math.sqrt(x.reduce((s, v) => s + v * v, 0))
    return x.map((v) => v / length)
}

export const embedImage = (w: Weights, seen: Stack): Float64Array => {
    const t = w.tensors
    return unit(times(t["v.proj"], norm(seen.stream[seen.stream.length - 1][0], t["v.n.g"], t["v.n.b"])))
}

export const words = (w: Weights, text: string[]): number[] => {
    const vocabulary = w.about.vocabulary as string[]
    return [...text.map((x) => vocabulary.indexOf(x)), vocabulary.indexOf("<end>")]
}

export const read = ({tensors: t, about}: Weights, tokens: number[]): Stack => {
    const d = t["t.token"].shape[1]
    return stack(t, tokens.map((x, i) => plus(rowOf(t["t.token"].data, d, x), rowOf(t["t.position"].data, d, i))), Number(about.heads), "t.")
}

export const embedText = (w: Weights, text: string[]): Float64Array => {
    const t = w.tensors
    const {stream} = read(w, words(w, text))
    const last = stream[stream.length - 1]
    return unit(times(t["t.proj"], norm(last[last.length - 1], t["t.n.g"], t["t.n.b"])))
}

export const similarity = (w: Weights, image: Float64Array, captions: string[][]): number[] => {
    const e = embedImage(w, see(w, image))
    const scale = Math.exp(w.tensors.scale.data[0])
    return captions.map((c) => scale * embedText(w, c).reduce((s, v, i) => s + v * e[i], 0))
}
