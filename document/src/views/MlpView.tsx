import {useEffect} from "react"
import * as THREE from "three"
import {forward, Matrix, matrix, Params, Spec, Trace} from "../engine/mlp"
import {Points} from "../engine/points"
import {useTr} from "../i18n"
import {empty, frame, onPlane, Plane, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {Surface, zeroLine} from "../ui/surface"
import {signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

// 입력, hidden layer, 출력을 왼쪽에서 오른쪽으로 세운다. 판 하나가 unit 하나이고, 판의 칸은 입력 평면의 위치이다.

export const REACH = 2.5            // x1, x2는 -2.5..2.5
const CELLS = 40
const SIDE = CELLS + 1
const SIZE = 6.2                    // 출력 곡면의 한 변
const HEIGHT = 1.9
const CLASSES = ["#fb7185", "#22d3ee"]

export const GRID = matrix(SIDE * SIDE, 2, Array.from({length: SIDE * SIDE}, (_, i) =>
    [(2 * (i % SIDE) / CELLS - 1) * REACH, (2 * Math.floor(i / SIDE) / CELLS - 1) * REACH]).flat())

export interface UnitId {
    layer: number                   // 1부터 센다
    unit: number
}

export interface MlpPicture {
    spec: Spec
    params: Params
    points: Points
}

const column = ({cols, data}: Matrix, k: number) => Float64Array.from({length: data.length / cols}, (_, r) => data[r * cols + k])

const build = ({scene, redraw, onPick}: Stage) => {
    const [layers, links, marks] = [new THREE.Group(), new THREE.Group(), new THREE.Group()]
    const output = new Surface(CELLS, SIZE)
    output.mesh.position.set(8.2, -0.4, 0)
    const zero = new THREE.Mesh(new THREE.PlaneGeometry(SIZE, SIZE),
        new THREE.MeshBasicMaterial({color: "#94a3b8", transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false}))
    zero.rotation.x = -Math.PI / 2
    zero.position.copy(output.mesh.position)
    const title = titleAbove({x: 8.2, y: 0, side: 6}, "output z")
    scene.add(layers, links, marks, output.mesh, zero, title)

    let tiles: Array<{id: UnitId; plane: Plane; tile: Tile}> = []
    let built = ""
    let trace: Trace | null = null
    let scale = 1

    const arrange = (sizes: number[]) => {
        empty(layers)
        const columns = sizes.length - 1
        tiles = sizes.slice(0, -1).flatMap((n, l) => {
            const x = -8.6 + l * (columns === 2 ? 6.4 : 4.6)
            const side = Math.min(1.7, 7.6 / n)
            return Array.from({length: n}, (_, k) => {
                const plane = {x, y: ((n - 1) / 2 - k) * side * 1.16, side}
                const tile = new Tile(SIDE, SIDE, side)
                stand(tile.mesh, plane)
                layers.add(tile.mesh)
                if (k === 0) layers.add(titleAbove(plane, l === 0 ? "input x" : `hidden ${l}`, 0.5))
                return {id: {layer: l, unit: k}, plane, tile}
            })
        })
    }
    const planeOf = (layer: number, unit: number) => tiles.find(({id}) => id.layer === layer && id.unit === unit)!.plane
    // 판의 첫 줄은 위쪽이고 격자의 첫 줄은 x2가 가장 작은 쪽이다.
    const flipped = (values: Float64Array) => Float64Array.from(values, (_, i) => values[(SIDE - 1 - Math.floor(i / SIDE)) * SIDE + i % SIDE])
    const lift = (line: Array<[number, number]>, height: number) => line.map(([a, b]) => output.on(a, b, height))

    return {
        paint: ({spec, params, points}: MlpPicture) => {
            const key = spec.sizes.join()
            if (key !== built) arrange(spec.sizes)
            built = key
            const depth = spec.sizes.length - 1
            trace = forward(spec, params, GRID)
            for (const {id: {layer, unit}, tile} of tiles) {
                const values = column(trace.a[layer], unit)
                const top = values.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9)
                tile.paint(flipped(values), (v) => signed(v / top))
            }
            const z = trace.z[depth].data
            scale = z.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9)
            output.paint((i) => z[i] / scale * HEIGHT, (i) => signed(z[i] / scale * 2.5))
            empty(links)
            for (let l = 1; l <= depth; l++) {
                const w = params[`W${l}`]
                const top = w.data.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9)
                w.data.forEach((v, i) => {
                    const strength = Math.abs(v) / top
                    if (strength < 0.03) return
                    const from = onPlane(planeOf(l - 1, i % w.cols), 1, 0.5)
                    const to = l === depth ? new THREE.Vector3(8.2 - SIZE / 2, -0.4, 0) : onPlane(planeOf(l, Math.floor(i / w.cols)), 0, 0.5)
                    links.add(segments([from, to], v > 0 ? "#22b8d4" : "#f43f5e", 0.12 + 0.88 * strength))
                })
            }
            // 실제 점의 출력은 격자 사이를 보간하지 않고 다시 계산한다.
            const out = forward(spec, params, points.x).z[depth].data
            out.forEach((v, r) => {
                const [a, b] = [points.x.data[2 * r] / REACH, points.x.data[2 * r + 1] / REACH]
                if (Math.max(Math.abs(a), Math.abs(b)) > 1) return
                const ball = new THREE.Mesh(new THREE.SphereGeometry(0.09, 10, 8), new THREE.MeshLambertMaterial({color: CLASSES[points.y.data[r]]}))
                ball.position.copy(output.on(a, b))
                ball.position.y = v / scale * HEIGHT - 0.4 + 0.06
                links.add(ball)
            })
            redraw()
        },
        mark: ({layer, unit}: UnitId) => {
            if (!trace) return
            empty(marks)
            const depth = trace.z.length - 1
            for (let l = 1; l < depth; l++) for (let k = 0; k < trace.z[l].cols; k++) {
                const own = l === layer && k === unit
                const line = zeroLine(column(trace.z[l], k), CELLS)
                if (line.length) marks.add(segments(lift(line, own ? 0.06 : 0.03), own ? "#ff5c8a" : "#cbd5e1", own ? 1 : 0.55))
            }
            const boundary = zeroLine(trace.z[depth].data, CELLS)
            if (boundary.length) marks.add(segments(lift(boundary, 0.05), "#facc15"))
            marks.add(segments(frame(planeOf(layer, unit), 0, 0, 1, 1), "#ff5c8a"))
            redraw()
        },
        listen: (use: (id: UnitId) => void) => onPick(() => tiles.filter(({id}) => id.layer > 0).map(({tile}) => tile.mesh), (hit) => {
            const found = tiles.find(({tile}) => tile.mesh === hit.object)
            if (found) use(found.id)
        }),
    }
}

const MlpView = ({picture, unit, onPick}: {picture: MlpPicture; unit: UnitId; onPick: (id: UnitId) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-5, 8.5, 21], target: [0.4, -0.2, 0]}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => {
        handle?.paint(picture)
        handle?.mark(unit)
    }, [handle, picture, unit])
    return <StageBox box={box} error={error} move={move}
                     label={t("Units of a multilayer perceptron over the input plane in 3D", "입력 평면 위에서 multilayer perceptron의 각 unit을 나타낸 3D 그림")}/>
}

export default MlpView
