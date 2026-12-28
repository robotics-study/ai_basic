import {Rng} from "./rng"
import {COLORS, inside, SHAPES} from "./scenes"

// Mirrors python/ai/vision/shapes.py: the same seed gives the same scene and the same pixels.

export const SIZE = 64
const MOST = 5
const NOISE = 0.08
const PAINT = Object.values(COLORS)

export interface Thing {
    kind: number            // index into SHAPES
    color: number
    light: number           // factor on the color
    x: number               // center in pixels
    y: number
    r: number               // half of the size, an integer plus 1/2
}

export interface Scene {
    things: Thing[]         // later ones cover earlier ones
    table: number           // gray level of the background
}

export type Box = [number, number, number, number]      // left, top, right, bottom

const integer = (rng: Rng, low: number, high: number): number => low + Math.floor(rng.uniform() * (high - low + 1))

const covers = (t: Thing, row: number, col: number): boolean => inside(SHAPES[t.kind], col - t.x, row - t.y, t.r)

// Index of the visible thing at every pixel, -1 on the table.
export const owners = ({things}: Scene): Int32Array => {
    const out = new Int32Array(SIZE * SIZE).fill(-1)
    things.forEach((t, i) => {
        for (let k = 0; k < out.length; k++) if (covers(t, Math.floor(k / SIZE), k % SIZE)) out[k] = i
    })
    return out
}

// Of the whole shape, including parts that are covered.
export const box = (t: Thing): Box => {
    const alone = owners({things: [t], table: 0})
    let [left, top, right, bottom] = [SIZE, SIZE, 0, 0]
    alone.forEach((v, k) => {
        if (v < 0) return
        const [row, col] = [Math.floor(k / SIZE), k % SIZE]
        left = Math.min(left, col)
        top = Math.min(top, row)
        right = Math.max(right, col + 1)
        bottom = Math.max(bottom, row + 1)
    })
    return [left, top, right, bottom]
}

const count = (values: Int32Array, v: number): number => values.reduce((n, x) => n + Number(x === v), 0)

export const randomScene = (rng: Rng): Scene => {
    const wanted = integer(rng, 1, MOST)
    const table = 0.1 + 0.2 * rng.uniform()
    let things: Thing[] = []
    for (let i = 0; i < 4 * MOST && things.length < wanted; i++) {
        const n = integer(rng, 5, 13)
        const [kind, color] = [integer(rng, 0, 3), integer(rng, 0, 3)]
        const light = 0.6 + 0.4 * rng.uniform()
        const x = integer(rng, n + 1, SIZE - 2 - n)
        const more = [...things, {kind, color, light, x, y: integer(rng, n + 1, SIZE - 2 - n), r: n + 0.5}]
        const seen = owners({things: more, table})
        if (more.every((t, j) => 2 * count(seen, j) >= count(owners({things: [t], table}), 0))) things = more
    }
    return {things, table}
}

// (3, 64, 64) flattened as channel, row, column.
export const render = (scene: Scene): Float64Array => {
    const image = new Float64Array(3 * SIZE * SIZE).fill(scene.table)
    owners(scene).forEach((i, k) => {
        if (i < 0) return
        const {color, light} = scene.things[i]
        PAINT[color].forEach((v, c) => { image[c * SIZE * SIZE + k] = light * v })
    })
    return image
}

export const photograph = (seed: number): {scene: Scene; image: Float64Array} => {
    const rng = new Rng(seed)
    const scene = randomScene(rng)
    const noise = rng.normals(3 * SIZE * SIZE)
    return {scene, image: render(scene).map((v, i) => v + NOISE * noise[i])}
}

// Class of every pixel: 0 for the table, 1 + index into SHAPES for a shape.
export const classes = (scene: Scene): Int32Array => owners(scene).map((i) => (i < 0 ? 0 : 1 + scene.things[i].kind))
