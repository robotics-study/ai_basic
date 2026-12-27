import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import StageBox from "../ui/StageBox"
import {addBars, addPipes, empty, frame, onPlane, Pipe, Plane, Point, Prediction, segments, stand, titleAbove} from "../ui/flow"
import {heat, label, signed, Tile, visible} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

// 한 step의 계산을 왼쪽에서 오른쪽으로 놓은 layer들. 이전 step의 상태도 입력 layer에 함께 둔다.

export type Kind = "rnn" | "lstm"
export type PlaneName = "hPrev" | "cPrev" | "forget" | "input" | "candidate" | "output" | "c" | "h"

export interface Unit {
    plane: PlaneName
    k: number            // 256개 성분 중 몇 번째인가
}

// 선택한 unit이 읽는 이전 layer의 unit.
export interface Link extends Unit {
    positive: boolean
}

export interface StepData {
    planes: Partial<Record<PlaneName, Float64Array>>
    token: number
    predictions: Prediction[]
}

interface PlaneSpec extends Plane {
    title: string
    gate?: boolean
}

interface Layout {
    planes: Partial<Record<PlaneName, PlaneSpec>>
    letters: {x: number; y: number; side: number}
    bars: number
    pipes: Pipe[]          // 흐린 관은 다음 step으로 넘어가는 상태다
    from: Point
    target: Point
}

const STATE = "#6366f1"
const CELL = "#f59e0b"
const INPUT = "#0ea5c6"
const OUT = "#10b981"
const GATE = "#c9a227"
const CELLS = 16
const LAYOUTS: Record<Kind, Layout> = {
    rnn: {
        letters: {x: -8, y: 3, side: 3.4},
        planes: {
            hPrev: {title: "h(t-1)", x: -8, y: -2.3, side: 3.8},
            h: {title: "h(t)", x: 0, y: 0, side: 5.2},
        },
        bars: 7,
        pipes: [
            {path: [[-6.5, 3, 0], [-4.2, 3, 0], [-4.2, 0.9, 0], [-2.2, 0.9, 0]], color: INPUT, stage: 0},
            {path: [[-6.4, -2.3, 0], [-4.2, -2.3, 0], [-4.2, -0.9, 0], [-2.2, -0.9, 0]], color: STATE, stage: 0},
            {path: [[2.2, 0, 0], [6.1, 0, 0]], color: OUT, stage: 1},
            {path: [[0, -2.7, 0], [0, -5.2, 0], [-10.8, -5.2, 0], [-10.8, -2.3, 0], [-9.6, -2.3, 0]], color: STATE},
        ],
        from: [-6, 4.5, 25], target: [-0.3, -0.3, 0],
    },
    lstm: {
        letters: {x: -11, y: -3.6, side: 2.8},
        planes: {
            cPrev: {title: "c(t-1)", x: -11, y: 3.9, side: 2.6},
            hPrev: {title: "h(t-1)", x: -11, y: 0.2, side: 2.6},
            forget: {title: "forget", x: -4.4, y: 4, side: 2.2, gate: true},
            input: {title: "input", x: -4.4, y: 1.2, side: 2.2, gate: true},
            candidate: {title: "candidate", x: -4.4, y: -1.6, side: 2.2},
            output: {title: "output", x: -4.4, y: -4.4, side: 2.2, gate: true},
            c: {title: "c(t)", x: 2.6, y: 1.2, side: 3.6},
            h: {title: "h(t)", x: 8, y: -2.4, side: 3.2},
        },
        bars: 11.8,
        pipes: [
            {path: [[-9.9, 0.2, 0], [-7.4, 0.2, 0], [-7.4, 4, 0], [-5.4, 4, 0]], color: STATE, stage: 0},
            {path: [[-7.4, 1.2, 0], [-5.4, 1.2, 0]], color: STATE, stage: 0},
            {path: [[-9.8, -3.6, 0], [-7.4, -3.6, 0], [-7.4, 0.2, 0]], color: INPUT, stage: 0},
            {path: [[-7.4, -1.6, 0], [-5.4, -1.6, 0]], color: STATE, stage: 0},
            {path: [[-7.4, -3.6, 0], [-7.4, -4.4, 0], [-5.4, -4.4, 0]], color: STATE, stage: 0},
            {path: [[-9.9, 3.9, 0], [-8.4, 3.9, 0], [-8.4, 6.2, 0], [2.6, 6.2, 0], [2.6, 3.8, 0]], color: CELL, stage: 1},
            {path: [[-3.5, 4, 0], [-0.9, 4, 0], [-0.9, 2.2, 0], [1.1, 2.2, 0]], color: GATE, stage: 1},
            {path: [[-3.5, 1.2, 0], [1.1, 1.2, 0]], color: GATE, stage: 1},
            {path: [[-3.5, -1.6, 0], [-0.9, -1.6, 0], [-0.9, 0.2, 0], [1.1, 0.2, 0]], color: GATE, stage: 1},
            {path: [[4.1, 1.2, 0], [5.6, 1.2, 0], [5.6, -1.9, 0], [6.6, -1.9, 0]], color: CELL, stage: 2},
            {path: [[-3.5, -4.4, 0], [5.6, -4.4, 0], [5.6, -2.9, 0], [6.6, -2.9, 0]], color: GATE, stage: 2},
            {path: [[9.4, -2.4, 0], [10.9, -2.4, 0]], color: OUT, stage: 3},
            {path: [[8, -4.1, 0], [8, -6.4, 0], [-13.4, -6.4, 0], [-13.4, 0.2, 0], [-12.1, 0.2, 0]], color: STATE},
            {path: [[4.1, 2.2, 0], [4.9, 2.2, 0], [4.9, 7.2, 0], [-13.4, 7.2, 0], [-13.4, 3.9, 0], [-12.1, 3.9, 0]], color: CELL},
        ],
        from: [-7, 5, 31], target: [0, 0.3, 0],
    },
}

const cellAt = (p: PlaneSpec, k: number) => onPlane(p, (k % CELLS + 0.5) / CELLS, (Math.floor(k / CELLS) + 0.5) / CELLS)
const cellFrame = (p: PlaneSpec, k: number) => {
    const [row, col] = [Math.floor(k / CELLS), k % CELLS]
    return frame(p, col / CELLS, row / CELLS, (col + 1) / CELLS, (row + 1) / CELLS)
}

const buildFor = (kind: Kind, alphabet: string) => (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const layout = LAYOUTS[kind]
    const tiles = (Object.entries(layout.planes) as Array<[PlaneName, PlaneSpec]>).map(([name, spec]) => {
        const tile = new Tile(CELLS, CELLS, spec.side)
        stand(tile.mesh, spec)
        scene.add(tile.mesh, titleAbove(spec, spec.title))
        return {name, spec, tile}
    })

    const {letters} = layout
    const pitch = letters.side / 6
    const letterAt = (i: number, lift = 0.06) => onPlane(letters, (i % 6 + 0.5) / 6, (Math.floor(i / 6) + 0.5) / 6, lift)
    const slate = new THREE.Mesh(new THREE.PlaneGeometry(letters.side, letters.side),
        new THREE.MeshBasicMaterial({color: "#131b34", side: THREE.DoubleSide}))
    stand(slate, letters)
    const lamp = new THREE.Mesh(new THREE.PlaneGeometry(pitch, pitch), new THREE.MeshBasicMaterial({color: "#facc15", side: THREE.DoubleSide}))
    stand(lamp, letters)
    scene.add(titleAbove(letters, "x(t)"), slate, lamp)
    ;[...alphabet].forEach((c, i) => {
        const sprite = label(visible(c), pitch * 0.95, "#9fb0cc")
        sprite.position.copy(letterAt(i, 0.2))
        scene.add(sprite)
    })

    addPipes(stage, layout.pipes)
    const paintBars = addBars(scene, layout.bars, kind === "rnn" ? 3 : 0.6)
    const back = label("next step", 0.55)
    back.position.set(kind === "rnn" ? -4 : 1.5, kind === "rnn" ? -4.8 : -5.95, 0)
    const lines = new THREE.Group()
    scene.add(back, lines)
    return {
        paint: ({planes, token, predictions}: StepData) => {
            for (const {name, spec, tile} of tiles) tile.paint(planes[name]!, spec.gate ? heat : signed)
            lamp.position.copy(letterAt(token))
            paintBars(predictions)
            redraw()
        },
        mark: (unit: Unit, links: Link[], usesInput: boolean, token: number) => {
            empty(lines)
            const spec = layout.planes[unit.plane]
            if (!spec) return
            const own = cellAt(spec, unit.k)
            lines.add(segments(cellFrame(spec, unit.k), "#f59e0b"))
            for (const link of links) {
                const source = layout.planes[link.plane]
                if (!source) continue
                lines.add(segments([...cellFrame(source, link.k), cellAt(source, link.k), own], link.positive ? "#22b8d4" : "#f43f5e"))
            }
            if (usesInput) lines.add(segments([letterAt(token), own], "#facc15"))
            redraw()
        },
        listen: (use: (unit: Unit) => void) => onPick(() => tiles.map((x) => x.tile.mesh), (hit) => {
            const found = tiles.find((x) => x.tile.mesh === hit.object)
            if (!found || !hit.uv) return
            const {row, col} = found.tile.cell(hit.uv)
            use({plane: found.name, k: row * CELLS + col})
        }),
    }
}

interface LayerViewProps {
    kind: Kind
    alphabet: string
    step: StepData
    unit: Unit
    links: Link[]
    usesInput: boolean
    onPick: (unit: Unit) => void
}

const LayerView = ({kind, alphabet, step, unit, links, usesInput, onPick}: LayerViewProps) => {
    const t = useTr()
    const {from, target} = LAYOUTS[kind]
    const {box, handle, error, move} = useScene({from, target, fov: 30}, buildFor(kind, alphabet))
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(step), [handle, step])
    useEffect(() => void handle?.mark(unit, links, usesInput, step.token), [handle, unit, links, usesInput, step])
    return <StageBox box={box} error={error} move={move}
                     label={t("Layers of one time step in 3D", "한 time step의 layer를 나타낸 3D 그림")}/>
}

export default LayerView
