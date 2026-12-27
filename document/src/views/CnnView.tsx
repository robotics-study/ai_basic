import {useEffect} from "react"
import * as THREE from "three"
import {CnnTrace, Maps} from "../engine/cnn"
import {useTr} from "../i18n"
import StageBox from "../ui/StageBox"
import {heat, label, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export type LayerName = "input" | "relu1" | "pool1" | "relu2" | "pool2"

export interface Unit {
    layer: LayerName
    map: number
    row: number
    col: number
}

interface LayerSpec {
    name: LayerName
    title: string
    x: number
    size: number         // 한 변의 칸 수
    side: number         // 화면에서 한 변의 길이
    across: number       // 한 줄에 놓는 map의 수
    maps: number
    source?: LayerName
    kernel: number       // 이 layer의 칸 하나가 앞 layer에서 보는 창의 크기
}

const LAYERS: LayerSpec[] = [
    {name: "input", title: "input 28×28", x: -9.5, size: 28, side: 4.2, across: 1, maps: 1, kernel: 1},
    {name: "relu1", title: "conv 8", x: -4.6, size: 28, side: 1.9, across: 2, maps: 8, source: "input", kernel: 3},
    {name: "pool1", title: "pool 14×14", x: -0.6, size: 14, side: 1.4, across: 2, maps: 8, source: "relu1", kernel: 2},
    {name: "relu2", title: "conv 16", x: 3.4, size: 14, side: 1.4, across: 4, maps: 16, source: "pool1", kernel: 3},
    {name: "pool2", title: "pool 7×7", x: 8, size: 7, side: 1.0, across: 4, maps: 16, source: "relu2", kernel: 2},
]
const specOf = (name: LayerName) => LAYERS.find((l) => l.name === name)!
const GAP = 1.13

// map의 가운데. 판은 x축을 바라보고 서 있고 x가 커지는 쪽이 깊은 layer이다.
const centre = (l: LayerSpec, map: number): THREE.Vector3 => {
    const down = Math.ceil(l.maps / l.across)
    const col = map % l.across - (l.across - 1) / 2
    const row = Math.floor(map / l.across) - (down - 1) / 2
    return new THREE.Vector3(l.x, -row * l.side * GAP, -col * l.side * GAP)
}

// (row, col)에서 시작하는 span칸짜리 정사각형의 네 꼭짓점.
const corners = (l: LayerSpec, map: number, row: number, col: number, span: number): THREE.Vector3[] => {
    const c = centre(l, map)
    const unit = l.side / l.size
    const clamp = (v: number) => Math.min(Math.max(v, 0), l.size)
    const at = (r: number, k: number) => new THREE.Vector3(
        l.x - 0.02, c.y + l.side / 2 - clamp(r) * unit, c.z + l.side / 2 - clamp(k) * unit)
    return [at(row, col), at(row, col + span), at(row + span, col + span), at(row + span, col)]
}

const build = ({scene, redraw, onPick}: Stage) => {
    const tiles = LAYERS.map((l) => {
        const title = label(l.title, 0.5)
        title.position.set(l.x, centre(l, 0).y + l.side / 2 + 0.55, 0)
        scene.add(title)
        return Array.from({length: l.maps}, (_, m) => {
            const tile = new Tile(l.size, l.size, l.side)
            tile.mesh.position.copy(centre(l, m))
            tile.mesh.rotation.y = -Math.PI / 2      // 앞면이 입력 쪽을 본다
            scene.add(tile.mesh)
            return tile
        })
    })
    const bars = Array.from({length: 10}, (_, d) => {
        const y = (4.5 - d) * 0.62
        const bar = new THREE.Mesh(new THREE.BoxGeometry(1, 0.42, 0.42), new THREE.MeshBasicMaterial())
        bar.position.set(11.6, y, 0)
        const name = label(String(d), 0.5)
        name.position.set(11.1, y, 0)
        scene.add(bar, name)
        return bar
    })
    const lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({color: "#f59e0b"}))
    lines.frustumCulled = false
    scene.add(lines)

    return {
        paint: (trace: CnnTrace) => {
            LAYERS.forEach((l, i) => {
                const maps: Maps = trace[l.name]
                const top = maps.data.reduce((a, b) => Math.max(a, b), 1e-6)
                tiles[i].forEach((tile, m) => tile.paint(maps.data, (v) => heat(v / top), m * l.size * l.size))
            })
            const best = trace.probs.indexOf(Math.max(...trace.probs))
            bars.forEach((bar, d) => {
                const w = 0.06 + 2.2 * trace.probs[d]
                bar.scale.x = w
                bar.position.x = 11.5 + w / 2
                bar.material.color.set(d === best ? "#22d3ee" : "#6366f1")
            })
            redraw()
        },
        mark: ({layer, map, row, col}: Unit) => {
            const l = specOf(layer)
            const own = corners(l, map, row, col, 1)
            const points: THREE.Vector3[] = []
            const outline = (q: THREE.Vector3[]) => q.forEach((p, i) => points.push(p, q[(i + 1) % 4]))
            outline(own)
            if (l.source) {
                const from = specOf(l.source)
                const pooled = l.kernel === 2
                const [r, c] = pooled ? [2 * row, 2 * col] : [row - 1, col - 1]
                // pooling은 같은 번호의 map 하나만 보고, convolution은 앞 layer의 모든 map을 본다.
                const maps = pooled ? [map] : Array.from({length: from.maps}, (_, m) => m)
                for (const m of maps) {
                    const patch = corners(from, m, r, c, l.kernel)
                    outline(patch)
                    patch.forEach((p, i) => points.push(p, own[i]))
                }
            }
            lines.geometry.dispose()
            lines.geometry = new THREE.BufferGeometry().setFromPoints(points)
            redraw()
        },
        listen: (use: (unit: Unit) => void) => onPick(() => tiles.flat().map((x) => x.mesh), (hit) => {
            tiles.forEach((layer, i) => layer.forEach((tile, map) => {
                if (tile.mesh === hit.object && hit.uv) use({layer: LAYERS[i].name, map, ...tile.cell(hit.uv)})
            }))
        }),
    }
}

const CnnView = ({trace, unit, onPick}: {trace: CnnTrace; unit: Unit; onPick: (unit: Unit) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-13.5, 6.5, 19.5], target: [-0.6, 0, 0]}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(trace), [handle, trace])
    useEffect(() => void handle?.mark(unit), [handle, unit])
    return <StageBox box={box} error={error} move={move}
                     label={t("Activations of every layer in 3D", "모든 layer의 activation을 나타낸 3D 그림")}/>
}

export default CnnView
