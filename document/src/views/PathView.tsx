import {useEffect} from "react"
import * as THREE from "three"
import {Matrix} from "../engine/mlp"
import {Kind} from "../engine/planar"
import {useTr} from "../i18n"
import {empty, redrawSegments, segments} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export const REACH = 2.6            // 평면의 두 좌표는 -2.6..2.6만 그린다
export const CELLS = 44             // 시각 하나의 density를 나타내는 판의 한 변
const DRAWN = 36                    // 경로를 선으로 그리는 점의 수
const MOST = 400

export interface Panel {
    name: string
    color: string
    path: Matrix[]                  // 왼쪽이 noise, 오른쪽이 데이터이고 상태 사이의 간격은 같다
    density: Float64Array | null    // CELLS × CELLS, 첫 줄이 위쪽. 닫힌 형태가 없으면 null
}

export interface PathPicture {
    kind: Kind
    panels: Panel[]
    now: number                     // 0..1
    chosen: number                  // 계산을 표시할 점
}

// 판 가운데의 좌표. density를 계산할 때와 그릴 때 같은 순서를 쓴다.
export const PLATE: Array<[number, number]> = Array.from({length: CELLS * CELLS}, (_, i) =>
    [((i % CELLS + 0.5) / CELLS * 2 - 1) * REACH, (1 - (Math.floor(i / CELLS) + 0.5) / CELLS * 2) * REACH])

export const stateAt = (path: Matrix[], now: number): number => Math.floor(now * (path.length - 1) + 1e-9)

// gripper가 다가가는 물체. 오른쪽 끝의 평면에 놓는다.
const things = (kind: Kind, size: number): THREE.Object3D[] => {
    const material = () => new THREE.MeshLambertMaterial({color: "#94a3b8", transparent: true, opacity: 0.75})
    const at = (mesh: THREE.Mesh, x: number, y: number) => {
        mesh.position.set(0, y * size, -x * size)
        mesh.rotation.y = Math.PI / 2
        return mesh
    }
    const hoop = (radius: number, tube: number) => new THREE.Mesh(new THREE.TorusGeometry(radius * size, tube, 10, 48), material())
    if (kind === "rim") return [at(hoop(1.3, 0.05), 0, 0)]
    if (kind === "sides") return [at(hoop(0.95, 0.07), 0, 0), at(hoop(0.25, 0.05), -1.2, 0), at(hoop(0.25, 0.05), 1.2, 0)]
    return ([[-1.1, -0.6], [1.1, -0.8], [0.3, 1.2]] as const).map(([x, y]) =>
        at(new THREE.Mesh(new THREE.BoxGeometry(0.5 * size, 0.5 * size, 0.12), material()), x, y))
}

// 판이 하나 늘 때마다 가로로 붙인다. 장면은 한 번만 만들므로 판의 수는 그림마다 정해져 있다.
const build = (count: number, length: number, size: number) => ({scene, redraw, onPick}: Stage) => {
    const gap = 2 * REACH * size * 0.75
    const whole = count * length + (count - 1) * gap
    const panels = Array.from({length: count}, (_, p) => {
        const group = new THREE.Group()
        group.position.x = p * (length + gap) - whole / 2
        const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.075, 10, 8), new THREE.MeshLambertMaterial(), MOST)
        const [past, future] = [segments([], "#ffffff", 0.75), segments([], "#ffffff", 0.16)]
        const chosen = segments([], "#f43f5e")
        const ball = new THREE.Mesh(new THREE.SphereGeometry(0.17, 18, 12), new THREE.MeshLambertMaterial({color: "#f43f5e"}))
        const plate = new Tile(CELLS, CELLS, 2 * REACH * size)
        plate.mesh.rotation.y = -Math.PI / 2
        plate.mesh.material.transparent = true
        plate.mesh.material.opacity = 0.72
        plate.mesh.material.depthWrite = false
        const goal = new THREE.Group()
        goal.position.x = length
        for (const o of [dots, past, future, chosen]) o.frustumCulled = false
        group.add(plate.mesh, future, past, dots, chosen, ball, goal)
        for (const [text, x] of [["noise", 0], ["data", length]] as const) {
            const sprite = label(text, 0.55)
            sprite.position.set(x, -REACH * size - 0.5, 0)
            group.add(sprite)
        }
        scene.add(group)
        return {group, dots, past, future, chosen, ball, plate, goal, title: null as THREE.Sprite | null, name: "", kind: "" as Kind | ""}
    })
    const place = (path: Matrix[], i: number, n: number) =>
        new THREE.Vector3(n / (path.length - 1) * length, path[n].data[2 * i + 1] * size, -path[n].data[2 * i] * size)
    const line = (path: Matrix[], i: number, from: number, to: number): THREE.Vector3[] =>
        Array.from({length: Math.max(to - from, 0)}, (_, n) => [place(path, i, from + n), place(path, i, from + n + 1)]).flat()
    return {
        paint: ({kind, panels: shown, now, chosen}: PathPicture) => {
            shown.forEach(({name, color, path, density}, p) => {
                const v = panels[p]
                const state = stateAt(path, now)
                if (v.name !== name) {
                    if (v.title) {
                        v.title.removeFromParent()
                        v.title.material.map?.dispose()
                        v.title.material.dispose()
                    }
                    v.title = label(name, 0.62, color)
                    v.title.position.set(length / 2, REACH * size + 0.75, 0)
                    v.group.add(v.title)
                    v.name = name
                }
                if (v.kind !== kind) {
                    empty(v.goal)
                    v.goal.add(...things(kind, size))
                    v.kind = kind
                }
                const drawn = Array.from({length: Math.min(DRAWN, path[0].rows)}, (_, i) => i)
                redrawSegments(v.past, drawn.flatMap((i) => line(path, i, 0, state)))
                redrawSegments(v.future, drawn.flatMap((i) => line(path, i, state, path.length - 1)))
                redrawSegments(v.chosen, line(path, chosen, 0, path.length - 1))
                for (const o of [v.past, v.future]) (o.material as THREE.LineBasicMaterial).color.set(color)
                ;(v.dots.material as THREE.MeshLambertMaterial).color.set(color)
                v.dots.count = Math.min(path[0].rows, MOST)
                for (let i = 0; i < v.dots.count; i++) v.dots.setMatrixAt(i, new THREE.Matrix4().makeTranslation(place(path, i, state)))
                v.dots.instanceMatrix.needsUpdate = true
                // 누른 점을 찾는 계산이 이 경계를 쓴다. 점이 움직이면 다시 구해야 한다.
                v.dots.computeBoundingSphere()
                v.ball.position.copy(place(path, chosen, state))
                v.plate.mesh.position.x = state / (path.length - 1) * length
                v.plate.mesh.visible = density !== null
                if (density) {
                    const top = density.reduce((a, b) => Math.max(a, b), 1e-12)
                    // 제곱근을 쓰면 mode 사이의 낮은 값도 구별된다.
                    v.plate.paint(density, (d) => heat(Math.sqrt(d / top)))
                }
            })
            redraw()
        },
        listen: (use: (i: number) => void) => onPick(() => panels.map((p) => p.dots), ({instanceId}) => {
            if (instanceId !== undefined) use(instanceId)
        }),
    }
}

const TwoPanels = build(2, 8.6, 1.2)
const ThreePanels = build(3, 5.4, 1)

const PathView = ({picture, onPick}: {picture: PathPicture; onPick: (i: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene(
        {from: [-7.4, 5.8, 24.6], target: [0, 0, 0]}, picture.panels.length === 2 ? TwoPanels : ThreePanels)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Trajectories of points in the plane from noise to data, with the time as the horizontal axis",
                         "평면 위의 점이 noise에서 데이터로 이동하는 경로. 가로축은 시각이다.")}/>
}

export default PathView
