import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {addBars, addPipes, empty, frame, onPlane, Plane, Prediction, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, signed, Tile, visible} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

// transformer block 하나. 판의 한 줄이 글자 위치 하나이고, 글의 끝에서 WINDOW개만 그린다.

export const WINDOW = 16
export const HEADS = 4
const SHOWN = 32            // stream의 96개 성분 중 그리는 수

export interface Entry {
    head: number
    source: number          // 창 안에서 몇 번째 글자인가
}

export interface BlockData {
    chars: string[]                     // 창 안의 글자. 마지막이 선택한 위치다.
    into: Float64Array[]                // [위치][성분]
    weights: Float64Array[][]           // [head][읽는 위치][읽히는 위치], 창 안만
    mixed: Float64Array[]
    hidden: Float64Array                // 선택한 위치의 feed-forward unit 384개
    out: Float64Array[]
    predictions: Prediction[] | null    // 마지막 block에만 있다
}

const INTO: Plane = {x: -9.6, y: 0, side: 3.6, height: 11}
const MAPS: Plane[] = [4.65, 1.55, -1.55, -4.65].map((y) => ({x: -4, y, side: 2.5}))
const MIXED: Plane = {x: 1.2, y: 0, side: 3.6, height: 11}
const HIDDEN: Plane = {x: 6, y: 0, side: 2.8, height: 4.2}
const OUTPUT: Plane = {x: 10.6, y: 0, side: 3.6, height: 11}
const SKIP = "#f59e0b"
const MAIN = "#6366f1"

const build = (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const place = (tile: Tile, plane: Plane, title: string, size?: number) => {
        stand(tile.mesh, plane)
        scene.add(tile.mesh, titleAbove(plane, title, size))
        return tile
    }
    const streams = ([[INTO, "input x"], [MIXED, "after attention"], [OUTPUT, "output x"]] as Array<[Plane, string]>)
        .map(([p, name]) => place(new Tile(SHOWN, WINDOW, p.side, p.height), p, name))
    const maps = MAPS.map((p, i) => place(new Tile(WINDOW, WINDOW, p.side), p, `head ${i + 1}`, 0.5))
    const hidden = place(new Tile(16, 24, HIDDEN.side, HIDDEN.height), HIDDEN, "feed-forward")
    addPipes(stage, [
        ...MAPS.map(({y}) => ({path: [[-8.2, 0, 0], [-6.4, 0, 0], [-6.4, y, 0], [-5, y, 0]] as Array<[number, number, number]>, color: MAIN, stage: 0})),
        ...MAPS.map(({y}) => ({path: [[-2.9, y, 0], [-1.6, y, 0], [-1.6, 0, 0], [-0.3, 0, 0]] as Array<[number, number, number]>, color: "#c9a227", stage: 1})),
        {path: [[2.7, 0, 0], [4.8, 0, 0]], color: MAIN, stage: 2},
        {path: [[7.3, 0, 0], [9.1, 0, 0]], color: "#c9a227", stage: 3},
        {path: [[-9.6, -5.8, 0], [-9.6, -7.2, 0], [0.9, -7.2, 0], [0.9, -5.7, 0]], color: SKIP, stage: 1},
        {path: [[1.7, -5.8, 0], [1.7, -7.2, 0], [10.6, -7.2, 0], [10.6, -5.7, 0]], color: SKIP, stage: 3},
    ])
    for (const x of [-4.2, 6.2]) {
        const title = label("residual (+)", 0.5, SKIP)
        title.position.set(x, -7.7, 0)
        scene.add(title)
    }
    const names = new THREE.Group()
    const marks = new THREE.Group()
    const bars = new THREE.Group()
    scene.add(names, marks, bars)
    const paintBars = addBars(bars, 14.4, 3)
    const matrix = (rows: Float64Array[]): Float64Array => {
        const flat = new Float64Array(WINDOW * SHOWN)
        rows.forEach((r, i) => flat.set(r.subarray(0, SHOWN), i * SHOWN))
        const spread = Math.sqrt(flat.reduce((s, v) => s + v * v, 0) / Math.max(rows.length * SHOWN, 1))
        return flat.map((v) => v / (2 * spread))
    }
    return {
        paint: ({chars, into, weights, mixed, hidden: units, out, predictions}: BlockData) => {
            ;[into, mixed, out].forEach((rows, i) => streams[i].paint(matrix(rows), signed))
            maps.forEach((tile, h) => {
                const flat = new Float64Array(WINDOW * WINDOW)
                weights[h].forEach((r, i) => flat.set(r, i * WINDOW))
                tile.paint(flat, heat)
            })
            const top = Math.max(...units, 1e-6)
            hidden.paint(units.map((v) => v / top), heat)
            empty(names)
            chars.forEach((c, i) => {
                const name = label(visible(c), 0.68, i === chars.length - 1 ? "#eab308" : "#8b9bb4")
                name.position.copy(onPlane(INTO, -0.12, (i + 0.5) / WINDOW))
                names.add(name)
            })
            bars.visible = predictions !== null
            if (predictions) paintBars(predictions)
            redraw()
        },
        mark: ({head, source}: Entry, {chars, weights}: BlockData) => {
            empty(marks)
            const now = chars.length - 1
            const line = (i: number) => (i + 0.5) / WINDOW
            const strip = (p: Plane, i: number, color: string) => marks.add(segments(frame(p, 0, i / WINDOW, 1, (i + 1) / WINDOW), color))
            for (const p of [INTO, MIXED, OUTPUT]) strip(p, now, "#facc15")
            chars.forEach((_, i) => marks.add(segments(
                [onPlane(INTO, 1, line(i)), onPlane(MAPS[head], line(i), line(now))], "#eab308", 0.08 + 0.92 * weights[head][now][i])))
            strip(INTO, source, "#f59e0b")
            strip(MAPS[head], now, "#facc15")
            marks.add(segments(frame(MAPS[head], source / WINDOW, now / WINDOW, (source + 1) / WINDOW, (now + 1) / WINDOW), "#f43f5e"),
                segments([onPlane(MAPS[head], 1, line(now)), onPlane(MIXED, 0, line(now))], "#eab308"))
            redraw()
        },
        // 판에서 고른 칸의 head와 줄(읽는 위치), 열(읽히는 위치).
        listen: (use: (head: number, reader: number, source: number) => void) => onPick(() => maps.map((m) => m.mesh), (hit) => {
            const head = maps.findIndex((m) => m.mesh === hit.object)
            if (!hit.uv) return
            const {row, col} = maps[head].cell(hit.uv)
            use(head, row, col)
        }),
    }
}

interface TransformerViewProps {
    data: BlockData
    entry: Entry
    onPick: (head: number, reader: number, source: number) => void
}

const TransformerView = ({data, entry, onPick}: TransformerViewProps) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-6, 4.5, 33], target: [2.2, -0.9, 0], fov: 30}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(data), [handle, data])
    useEffect(() => void handle?.mark(entry, data), [handle, entry, data])
    return <StageBox box={box} error={error} move={move}
                     label={t("One transformer block in 3D", "Transformer block 하나를 나타낸 3D 그림")}/>
}

export default TransformerView
