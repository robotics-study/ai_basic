import {useEffect} from "react"
import * as THREE from "three"
import {Influence, Network, Report} from "../engine/architectures"
import {useTr} from "../i18n"
import {empty, redrawSegments, segments} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

const INPUT = {x: -9.5, side: 5.4}
const [FIRST, LAST] = [-5.2, 9.6]

export interface ArchitecturePicture {
    net: Network
    rows: Report[]                  // block마다 한 줄. classifier는 뺀다
    shares: number[]                // block이 전체 비용에서 차지하는 비율
    picked: number
    influence: Influence
}

const build = ({scene, redraw, onPick}: Stage) => {
    const boxes = new THREE.Group()
    const input = new THREE.Group()
    const cone = segments([], "#f59e0b")
    const spread = segments([], "#22d3ee")
    // 앞의 block에 가려도 선택한 block의 테두리가 보이게 한다.
    for (const lines of [cone, spread]) {
        lines.frustumCulled = false
        lines.renderOrder = 1
        if (lines.material instanceof THREE.LineBasicMaterial) lines.material.depthTest = false
    }
    scene.add(boxes, input, cone, spread)
    const title = label("input", 0.5)
    title.position.set(INPUT.x, INPUT.side / 2 + 0.5, 0)
    scene.add(title)
    let blocks: THREE.Mesh<THREE.BoxGeometry, THREE.MeshLambertMaterial>[] = []
    let plane: Tile | null = null
    let drawn: Network | null = null

    // map의 크기는 제곱근으로 줄여 그린다. 그대로 그리면 7×7 map이 보이지 않는다.
    const sideOf = (row: Report, net: Network) => INPUT.side * Math.sqrt(row.size / net.size)
    const place = (i: number, n: number) => FIRST + (n > 1 ? i / (n - 1) : 0) * (LAST - FIRST)
    // x에서 한 변이 side인 정사각형. 입력 쪽을 보고 서 있다.
    const square = (x: number, side: number): THREE.Vector3[] =>
        [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([y, z]) => new THREE.Vector3(x, y * side / 2, z * side / 2))
    const outline = (q: THREE.Vector3[]) => q.flatMap((p, i) => [p, q[(i + 1) % 4]])

    const rebuild = (net: Network, rows: Report[]) => {
        empty(boxes)
        const gap = (LAST - FIRST) / Math.max(rows.length - 1, 1)
        blocks = rows.map((row, i) => {
            const side = sideOf(row, net)
            const width = Math.min(0.062 * Math.log2(row.maps), 0.8 * gap)
            const mesh = new THREE.Mesh(new THREE.BoxGeometry(width, side, side), new THREE.MeshLambertMaterial())
            mesh.position.x = place(i, rows.length)
            boxes.add(mesh)
            if (row.size !== rows[i - 1]?.size) {
                const size = label(String(row.size), 0.46)
                size.position.set(mesh.position.x, side / 2 + 0.55, 0)
                boxes.add(size)
            }
            return mesh
        })
        if (plane?.rows !== net.size) {
            empty(input)
            plane = new Tile(net.size, net.size, INPUT.side)
            plane.mesh.position.x = INPUT.x
            plane.mesh.rotation.y = -Math.PI / 2
            input.add(plane.mesh)
        }
        drawn = net
    }
    return {
        paint: ({net, rows, shares, picked, influence}: ArchitecturePicture) => {
            if (net !== drawn) rebuild(net, rows)
            const most = Math.max(...shares, 1e-9)
            blocks.forEach((b, i) => {
                const [red, green, blue] = heat(0.12 + 0.88 * shares[i] / most)
                b.material.color.setRGB(red / 255, green / 255, blue / 255, THREE.SRGBColorSpace)
            })
            const top = influence.data.reduce((a, v) => Math.max(a, v), 1e-300)
            // 가장자리의 작은 값도 보이도록 제곱근으로 칠한다.
            plane?.paint(influence.data, (v) => heat(Math.sqrt(v / top)))
            const row = rows[picked]
            const pixel = INPUT.side / net.size
            const own = square(place(picked, rows.length), sideOf(row, net) + 0.12)
            const field = square(INPUT.x - 0.03, Math.min(row.field, net.size) * pixel)
            redrawSegments(cone, [...outline(own), ...outline(field), ...field.flatMap((p, i) => [p, own[i]])])
            redrawSegments(spread, outline(square(INPUT.x - 0.05, Math.min(4 * Math.sqrt(row.variance), net.size) * pixel)))
            redraw()
        },
        listen: (use: (block: number) => void) => onPick(() => blocks, ({object}) => use(blocks.findIndex((b) => b === object))),
    }
}

const ArchitectureView = ({picture, onPick}: {picture: ArchitecturePicture; onPick: (block: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-12, 5.5, 20], target: [-0.3, -0.3, 0]}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Blocks of the network and the receptive field of the selected block in 3D", "신경망의 block과 선택한 block의 receptive field를 나타낸 3D 그림")}/>
}

export default ArchitectureView
