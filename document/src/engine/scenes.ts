// Mirrors python/ai/multimodal/scenes.py. Every comparison uses exact half-integers, so the
// pixels are the same as in Python.

export const SIZE = 32
const CELL = 16
export const COLORS: Record<string, [number, number, number]> = {
    red: [1.0, 0.15, 0.15], green: [0.2, 0.85, 0.2], blue: [0.25, 0.4, 1.0], yellow: [1.0, 0.9, 0.1],
}
export const SHAPES = ["circle", "square", "triangle", "cross"]
export const CELLS = ["top left", "top right", "bottom left", "bottom right"]
const COUNTS = ["one", "two", "three", "four"]

export interface SceneObject {
    cell: number
    color: string
    shape: string
}

export const inside = (shape: string, dx: number, dy: number, r: number): boolean => {
    const big = Math.max(Math.abs(dx), Math.abs(dy))
    if (shape === "circle") return dx * dx + dy * dy <= r * r
    if (shape === "square") return big <= r - 1
    if (shape === "triangle") return -r <= dy && dy <= r - 1 && 2 * Math.abs(dx) <= dy + r
    return big <= r && Math.min(Math.abs(dx), Math.abs(dy)) <= 1.5
}

// (3, 32, 32) flattened as channel, row, column.
export const render = (scene: SceneObject[]): Float64Array => {
    const image = new Float64Array(3 * SIZE * SIZE)
    const centre = CELL / 2 - 0.5
    for (const {cell, color, shape} of scene) {
        const top = CELL * Math.floor(cell / 2)
        const left = CELL * (cell % 2)
        for (let y = 0; y < CELL; y++) for (let x = 0; x < CELL; x++) {
            if (!inside(shape, x - centre, y - centre, 5.5)) continue
            COLORS[color].forEach((v, c) => { image[(c * SIZE + top + y) * SIZE + left + x] = v })
        }
    }
    return image
}

const sorted = (scene: SceneObject[]) => [...scene].sort((a, b) => a.cell - b.cell)

export const caption = (scene: SceneObject[]): string[] =>
    sorted(scene).map(({cell, color, shape}) => `a ${color} ${shape} at the ${CELLS[cell]}`).join(" and ").split(" ")

export const questions = (scene: SceneObject[]): Array<[string[], string[]]> => {
    const words = (s: string) => s.split(" ")
    const out: Array<[string[], string[]]> = [[words("describe the image"), caption(scene)], [words("how many objects are there"), [COUNTS[scene.length - 1]]]]
    CELLS.forEach((name, cell) => {
        const o = scene.find((x) => x.cell === cell)
        out.push([words(`what is at the ${name}`), o ? words(`a ${o.color} ${o.shape}`) : ["nothing"]])
    })
    for (const shape of SHAPES) {
        const found = scene.filter((x) => x.shape === shape)
        if (found.length === 1) out.push([words(`what color is the ${shape}`), [found[0].color]])
    }
    for (const o of sorted(scene)) {
        if (scene.filter((x) => x.color === o.color && x.shape === o.shape).length === 1) out.push([words(`where is the ${o.color} ${o.shape}`), words(CELLS[o.cell])])
    }
    return out
}
