import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import StageBox from "../ui/StageBox"
import {heat, label, signed, Tile} from "../ui/tiles"
import {dispose, Stage, useScene} from "../ui/useScene"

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
    predictions: Array<{char: string; probability: number}>
}

type Point = [number, number, number]

interface PlaneSpec {
    title: string
    x: number
    y: number
    side: number
    gate?: boolean
}

interface Layout {
    planes: Partial<Record<PlaneName, PlaneSpec>>
    letters: {x: number; y: number; side: number}
    bars: number
    // 신호가 지나는 관. 같은 stage의 신호는 동시에 움직인다. 흐린 관은 다음 step으로 넘어가는 상태다.
    pipes: Array<{path: Point[]; color: string; stage?: number}>
    from: Point
    target: Point
}

const STATE = "#6366f1"
const CELL = "#f59e0b"
const INPUT = "#0ea5c6"
const OUT = "#10b981"
const GATE = "#c9a227"
const CELLS = 16
// 판은 입력 쪽(-x)과 독자 쪽(+z) 사이를 본다. 옆으로 완전히 세우면 칸이 눌려 보인다.
const TURN = 0.8
const ACROSS = new THREE.Vector3(Math.cos(TURN), 0, Math.sin(TURN))
const FRONT = new THREE.Vector3(-Math.sin(TURN), 0, Math.cos(TURN))

// 가운데가 (x, y)이고 한 변이 side인 판 위의 점. right와 down은 0..1이다.
const onPlane = ({x, y, side}: {x: number; y: number; side: number}, right: number, down: number, lift = 0.03): THREE.Vector3 =>
    new THREE.Vector3(x, y + (0.5 - down) * side, 0).addScaledVector(ACROSS, (right - 0.5) * side).addScaledVector(FRONT, lift)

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

const v = ([x, y, z]: Point) => new THREE.Vector3(x, y, z)

const pipe = (path: Point[], color: string, faint: boolean): THREE.Group => {
    const group = new THREE.Group()
    const radius = faint ? 0.05 : 0.09
    const material = () => new THREE.MeshLambertMaterial({color, transparent: faint, opacity: faint ? 0.45 : 1})
    const up = new THREE.Vector3(0, 1, 0)
    path.slice(1).forEach((to, i) => {
        const [a, b] = [v(path[i]), v(to)]
        const last = i === path.length - 2
        const way = b.clone().sub(a)
        const length = way.length() - (last ? 0.45 : 0)
        way.normalize()
        const rod = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, 12), material())
        rod.quaternion.setFromUnitVectors(up, way)
        rod.position.copy(a).addScaledVector(way, length / 2)
        group.add(rod)
        if (last) {
            const tip = new THREE.Mesh(new THREE.ConeGeometry(0.24, 0.45, 16), material())
            tip.quaternion.copy(rod.quaternion)
            tip.position.copy(b).addScaledVector(way, -0.225)
            group.add(tip)
        }
    })
    return group
}

const along = (path: Point[], t: number): THREE.Vector3 => {
    const points = path.map(v)
    const lengths = points.slice(1).map((p, i) => p.distanceTo(points[i]))
    let left = t * lengths.reduce((a, b) => a + b, 0)
    const i = lengths.findIndex((n) => left <= n || ((left -= n), false))
    return i < 0 ? points[points.length - 1] : points[i].clone().lerp(points[i + 1], left / lengths[i])
}

const cellAt = (p: PlaneSpec, k: number, [down, right]: [number, number] = [0.5, 0.5]): THREE.Vector3 =>
    onPlane(p, (k % CELLS + right) / CELLS, (Math.floor(k / CELLS) + down) / CELLS)

const SECONDS = 1

const buildFor = (kind: Kind, alphabet: string) => ({scene, redraw, animate, onPick}: Stage) => {
    const layout = LAYOUTS[kind]
    const tiles = (Object.entries(layout.planes) as Array<[PlaneName, PlaneSpec]>).map(([name, spec]) => {
        const tile = new Tile(CELLS, CELLS, spec.side)
        tile.mesh.position.set(spec.x, spec.y, 0)
        tile.mesh.rotation.y = -TURN
        const title = label(spec.title, 0.6)
        title.position.set(spec.x, spec.y + spec.side / 2 + 0.34, 0)
        scene.add(tile.mesh, title)
        return {name, spec, tile}
    })

    const {letters} = layout
    const pitch = letters.side / 6
    const letterAt = (i: number, lift = 0.06) => onPlane(letters, (i % 6 + 0.5) / 6, (Math.floor(i / 6) + 0.5) / 6, lift)
    const inputTitle = label("x(t)", 0.6)
    inputTitle.position.set(letters.x, letters.y + letters.side / 2 + 0.42, 0)
    const slate = new THREE.Mesh(new THREE.PlaneGeometry(letters.side, letters.side),
        new THREE.MeshBasicMaterial({color: "#131b34", side: THREE.DoubleSide}))
    slate.position.set(letters.x, letters.y, 0)
    slate.rotation.y = -TURN
    const lamp = new THREE.Mesh(new THREE.PlaneGeometry(pitch, pitch), new THREE.MeshBasicMaterial({color: "#facc15", side: THREE.DoubleSide}))
    lamp.rotation.y = -TURN
    scene.add(inputTitle, slate, lamp)
    ;[...alphabet].forEach((c, i) => {
        const sprite = label(c === " " ? "␣" : c === "\n" ? "↵" : c, pitch * 0.95, "#9fb0cc")
        sprite.position.copy(letterAt(i, 0.2))
        scene.add(sprite)
    })

    const outTitle = label("prediction", 0.6)
    const barsTop = kind === "rnn" ? 3 : 0.6
    outTitle.position.set(layout.bars + 0.6, barsTop + 0.9, 0)
    scene.add(outTitle)
    layout.pipes.forEach(({path, color, stage}) => scene.add(pipe(path, color, stage === undefined)))
    const back = label("next step", 0.55)
    back.position.set(kind === "rnn" ? -4 : 1.5, kind === "rnn" ? -4.8 : -5.95, 0)
    scene.add(back)

    const flows = layout.pipes.flatMap(({path, stage}) => (stage === undefined ? [] : [{path, stage}]))
    const balls = flows.map(() => {
        const ball = new THREE.Mesh(new THREE.SphereGeometry(0.22, 20, 14), new THREE.MeshBasicMaterial({color: "#ff5c8a"}))
        ball.visible = false
        scene.add(ball)
        return ball
    })
    const stages = Math.max(...flows.map((f) => f.stage)) + 1
    animate((now) => {
        const phase = now / SECONDS % (stages + 0.8)
        flows.forEach(({path, stage}, i) => {
            balls[i].visible = phase >= stage && phase < stage + 1
            if (balls[i].visible) balls[i].position.copy(along(path, phase - stage))
        })
    })

    const bars = new THREE.Group()
    const lines = new THREE.Group()
    scene.add(bars, lines)
    const empty = (group: THREE.Group) => {
        dispose(group)
        group.clear()
    }
    return {
        paint: ({planes, token, predictions}: StepData) => {
            for (const {name, spec, tile} of tiles) tile.paint(planes[name]!, spec.gate ? heat : signed)
            lamp.position.copy(letterAt(token))
            empty(bars)
            predictions.forEach(({char, probability}, i) => {
                const y = barsTop - i * 0.66
                const width = 0.06 + 2.6 * probability
                const bar = new THREE.Mesh(new THREE.BoxGeometry(width, 0.42, 0.42),
                    new THREE.MeshLambertMaterial({color: i === 0 ? "#22d3ee" : STATE}))
                bar.position.set(layout.bars + width / 2, y, 0)
                const name = label(char, 0.62)
                name.position.set(layout.bars - 0.4, y, 0)
                bars.add(bar, name)
            })
            redraw()
        },
        mark: (unit: Unit, links: Link[], usesInput: boolean, token: number) => {
            empty(lines)
            const spec = layout.planes[unit.plane]
            if (!spec) return
            const own = cellAt(spec, unit.k)
            const draw = (points: THREE.Vector3[], color: string) => lines.add(new THREE.LineSegments(
                new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({color})))
            const frame = (p: PlaneSpec, k: number) => ([[0, 0], [0, 1], [1, 1], [1, 0]] as Array<[number, number]>)
                .flatMap((c, i, all) => [cellAt(p, k, c), cellAt(p, k, all[(i + 1) % 4])])
            draw(frame(spec, unit.k), "#f59e0b")
            for (const link of links) {
                const source = layout.planes[link.plane]
                if (!source) continue
                draw([...frame(source, link.k), cellAt(source, link.k), own], link.positive ? "#22b8d4" : "#f43f5e")
            }
            if (usesInput) draw([letterAt(token), own], "#facc15")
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
    useEffect(() => void handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(step), [handle, step])
    useEffect(() => void handle?.mark(unit, links, usesInput, step.token), [handle, unit, links, usesInput, step])
    return <StageBox box={box} error={error} move={move}
                     label={t("Layers of one time step in 3D", "한 time step의 layer를 나타낸 3D 그림")}/>
}

export default LayerView
