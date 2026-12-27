import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {addBars, addPipes, empty, frame, onPlane, Pipe, Plane, Prediction, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

// LLM block 하나. 판의 한 줄이 token 하나이며 마지막 WINDOW개를 그린다.
// query head 네 개가 key-value head 두 개를 나누어 쓰는 것을 관으로 나타낸다.

export const WINDOW = 12
export const HEADS = 4
const GROUPS = 2
const SHOWN = 32            // stream의 160개 성분 중 그리는 수
const SIZE = 40             // head의 차원

export interface LlmBlockData {
    tokens: string[]
    reader: number                      // 창 안에서 읽는 token의 행
    into: Float64Array[]
    keys: Float64Array[][]              // [group][token]
    weights: Float64Array[][]           // [head][읽는 token][읽히는 token], 창 안만
    mixed: Float64Array[]
    gate: Float64Array                  // 선택한 token의 SwiGLU unit 432개
    up: Float64Array
    hidden: Float64Array
    out: Float64Array[]
    predictions: Prediction[] | null
}

const STREAM = {side: 3.4, height: 10}
const INTO: Plane = {x: -11, y: 0, ...STREAM}
const KV: Plane[] = [2.6, -2.6].map((y) => ({x: -6.6, y, side: 2.2, height: 4}))
const MAPS: Plane[] = [4.8, 1.6, -1.6, -4.8].map((y) => ({x: -2.4, y, side: 2.5}))
const MIXED: Plane = {x: 2.4, y: 0, ...STREAM}
const GATE: Plane = {x: 6.6, y: 2.7, side: 2, height: 2.7}
const UP: Plane = {x: 6.6, y: -2.7, side: 2, height: 2.7}
const PRODUCT: Plane = {x: 9.6, y: 0, side: 2, height: 2.7}
const OUT: Plane = {x: 13.4, y: 0, ...STREAM}
const MAIN = "#6366f1"
const SKIP = "#f59e0b"
const MIX = "#c9a227"

const build = (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const place = (tile: Tile, plane: Plane, title: string, size?: number) => {
        stand(tile.mesh, plane)
        scene.add(tile.mesh, titleAbove(plane, title, size))
        return tile
    }
    const streams = ([[INTO, "embedding"], [MIXED, "after attention"], [OUT, "output x"]] as Array<[Plane, string]>)
        .map(([p, name]) => place(new Tile(SHOWN, WINDOW, p.side, p.height), p, name))
    const kv = KV.map((p, g) => place(new Tile(SIZE, WINDOW, p.side, p.height), p, `K, V group ${g + 1}`, 0.5))
    const maps = MAPS.map((p, h) => place(new Tile(WINDOW, WINDOW, p.side), p, `query head ${h + 1}`, 0.46))
    const units = ([[GATE, "SiLU(gate)"], [UP, "up"], [PRODUCT, "product"]] as Array<[Plane, string]>)
        .map(([p, name]) => place(new Tile(18, 24, p.side, p.height), p, name, 0.5))
    const pipes: Pipe[] = [
        ...KV.map(({y}) => ({path: [[-9.2, 0, 0], [-8.4, 0, 0], [-8.4, y, 0], [-7.8, y, 0]], color: MAIN, stage: 0} as Pipe)),
        ...MAPS.map(({y}, h) => ({path: [[-5.4, KV[Math.floor(h / 2)].y, 0], [-4.5, KV[Math.floor(h / 2)].y, 0], [-4.5, y, 0], [-3.7, y, 0]], color: MAIN, stage: 1} as Pipe)),
        ...MAPS.map(({y}) => ({path: [[-1.1, y, 0], [-0.2, y, 0], [-0.2, 0, 0], [0.6, 0, 0]], color: MIX, stage: 2} as Pipe)),
        ...[GATE, UP].map(({y}) => ({path: [[4.2, 0, 0], [5, 0, 0], [5, y, 0], [5.5, y, 0]], color: MAIN, stage: 3} as Pipe)),
        ...[GATE, UP].map(({y}) => ({path: [[7.7, y, 0], [8.1, y, 0], [8.1, 0, 0], [8.5, 0, 0]], color: MIX, stage: 4} as Pipe)),
        {path: [[10.7, 0, 0], [11.6, 0, 0]], color: MIX, stage: 5},
        {path: [[-11, -5.2, 0], [-11, -6.8, 0], [2.2, -6.8, 0], [2.2, -5.1, 0]], color: SKIP, stage: 2},
        {path: [[2.7, -5.2, 0], [2.7, -6.8, 0], [13.4, -6.8, 0], [13.4, -5.1, 0]], color: SKIP, stage: 5},
    ]
    addPipes(stage, pipes)
    for (const x of [-4.4, 8]) {
        const name = label("residual (+)", 0.5, SKIP)
        name.position.set(x, -7.3, 0)
        scene.add(name)
    }
    const names = new THREE.Group()
    const marks = new THREE.Group()
    const bars = new THREE.Group()
    scene.add(names, marks, bars)
    const paintBars = addBars(bars, 17.2, 3.4)
    const matrix = (rows: ArrayLike<number>[], cols: number): Float64Array => {
        const flat = new Float64Array(WINDOW * cols)
        rows.forEach((r, i) => flat.set(Array.prototype.slice.call(r, 0, cols) as number[], i * cols))
        const spread = Math.sqrt(flat.reduce((s, v) => s + v * v, 0) / Math.max(rows.length * cols, 1))
        return flat.map((v) => v / (2 * spread || 1))
    }
    return {
        paint: (data: LlmBlockData) => {
            const {tokens, into, keys, weights, mixed, gate, up, hidden, out, predictions} = data
            ;[into, mixed, out].forEach((rows, i) => streams[i].paint(matrix(rows, SHOWN), signed))
            kv.forEach((tile, g) => tile.paint(matrix(keys[g], SIZE), signed))
            maps.forEach((tile, h) => {
                const flat = new Float64Array(WINDOW * WINDOW)
                weights[h].forEach((r, i) => flat.set(r, i * WINDOW))
                tile.paint(flat, heat)
            })
            const silu = gate.map((g) => g / (1 + Math.exp(-g)))
            ;[silu, up, hidden].forEach((x, i) => {
                const top = Math.max(...x.map(Math.abs), 1e-6)
                units[i].paint(x.map((v) => v / top), signed)
            })
            empty(names)
            tokens.forEach((text, i) => {
                const name = label(text, 0.56, i === data.reader ? "#eab308" : "#8b9bb4")
                name.position.copy(onPlane(INTO, 0, (i + 0.5) / WINDOW, 0.03)).add(new THREE.Vector3(-0.35 - 0.1 * text.length, 0, 0))
                names.add(name)
            })
            bars.visible = predictions !== null
            if (predictions) paintBars(predictions)
            redraw()
        },
        mark: (head: number, source: number, {tokens, weights, reader: now}: LlmBlockData) => {
            empty(marks)
            const line = (i: number) => (i + 0.5) / WINDOW
            const strip = (p: Plane, i: number, color: string) => marks.add(segments(frame(p, 0, i / WINDOW, 1, (i + 1) / WINDOW), color))
            const group = KV[Math.floor(head / (HEADS / GROUPS))]
            for (const p of [INTO, MIXED, OUT]) strip(p, now, "#facc15")
            strip(group, source, "#f59e0b")
            tokens.forEach((_, i) => marks.add(segments(
                [onPlane(group, 1, line(i)), onPlane(MAPS[head], line(i), line(now))], "#eab308", 0.08 + 0.92 * weights[head][now][i])))
            marks.add(segments(frame(MAPS[head], source / WINDOW, now / WINDOW, (source + 1) / WINDOW, (now + 1) / WINDOW), "#f43f5e"),
                segments(frame(group, 0, 0, 1, 1), "#f59e0b"))
            redraw()
        },
        listen: (use: (head: number, reader: number, source: number) => void) => onPick(() => maps.map((m) => m.mesh), (hit) => {
            const head = maps.findIndex((m) => m.mesh === hit.object)
            if (!hit.uv) return
            const {row, col} = maps[head].cell(hit.uv)
            use(head, row, col)
        }),
    }
}

interface LlmViewProps {
    data: LlmBlockData
    head: number
    source: number
    onPick: (head: number, reader: number, source: number) => void
}

const LlmView = ({data, head, source, onPick}: LlmViewProps) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-6, 4.5, 38], target: [3, -0.9, 0], fov: 30}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(data), [handle, data])
    useEffect(() => void handle?.mark(head, source, data), [handle, head, source, data])
    return <StageBox box={box} error={error} move={move}
                     label={t("One block of the language model in 3D", "language model의 block 하나를 나타낸 3D 그림")}/>
}

export default LlmView
