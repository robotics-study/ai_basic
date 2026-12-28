// Mirrors python/ai/action/tabletop.py. Positions are integers drawn centered at p - 0.5.
import {CELLS, COLORS, inside, SceneObject, SIZE} from "./scenes"


export const LIMIT = 40
const RADIUS = 5.5

export interface Thing {
    x: number
    y: number
    color: string
    shape: string
}

export interface World {
    things: Thing[]
    x: number
    y: number
    closed: boolean
    held: number | null
}

export interface Goal {
    thing: number
    cell: number
    words: string[]
}

export const centre = (cell: number): [number, number] => [8 + 16 * (cell % 2), 8 + 16 * Math.floor(cell / 2)]

export const place = (scene: SceneObject[], x: number, y: number): World => ({
    things: scene.map(({cell, color, shape}) => {
        const [cx, cy] = centre(cell)
        return {x: cx, y: cy, color, shape}
    }),
    x, y, closed: false, held: null,
})

export const goal = (world: World, thing: number, cell: number): Goal => {
    const {color, shape} = world.things[thing]
    return {thing, cell, words: `put the ${color} ${shape} at the ${CELLS[cell]}`.split(" ")}
}

export const render = (world: World): Float64Array => {
    const image = new Float64Array(3 * SIZE * SIZE)
    const paint = (y: number, x: number, rgb: readonly number[]) => rgb.forEach((v, c) => { image[(c * SIZE + y) * SIZE + x] = v })
    const order = world.things.map((_, i) => i).filter((i) => i !== world.held)
    if (world.held !== null) order.push(world.held)
    for (const i of order) {
        const t = world.things[i]
        const [x, y] = i === world.held ? [world.x, world.y] : [t.x, t.y]
        for (let r = 0; r < SIZE; r++) for (let c = 0; c < SIZE; c++) {
            if (inside(t.shape, c - (x - 0.5), r - (y - 0.5), RADIUS)) paint(r, c, COLORS[t.color])
        }
    }
    for (let r = 0; r < SIZE; r++) for (let c = 0; c < SIZE; c++) {
        const big = Math.max(Math.abs(c - (world.x - 0.5)), Math.abs(r - (world.y - 0.5)))
        if (world.closed ? big <= 1.5 : big === 3.5) paint(r, c, [1, 1, 1])
    }
    return image
}

export const step = (world: World, dx: number, dy: number, close: boolean): World => {
    const x = Math.min(Math.max(world.x + dx, 0), SIZE)
    const y = Math.min(Math.max(world.y + dy, 0), SIZE)
    let {things, held} = world
    if (close && !world.closed && held === null) {
        const near = things.findIndex((t) => Math.max(Math.abs(t.x - x), Math.abs(t.y - y)) <= 1)
        held = near >= 0 ? near : null
    }
    if (!close && held !== null) {
        things = things.map((t, i) => (i === held ? {...t, x, y} : t))
        held = null
    }
    return {things, x, y, closed: close, held}
}

export const done = (world: World, g: Goal): boolean => {
    const t = world.things[g.thing]
    const [cx, cy] = centre(g.cell)
    return world.held === null && Math.max(Math.abs(t.x - cx), Math.abs(t.y - cy)) <= 3
}

