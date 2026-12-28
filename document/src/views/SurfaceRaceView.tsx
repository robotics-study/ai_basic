import {useEffect} from "react"
import * as THREE from "three"
import {Point, Surface as Objective} from "../engine/optimization"
import {useTr} from "../i18n"
import {redrawSegments, segments} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {Surface} from "../ui/surface"
import {heat, label} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export const REACH = 2              // 두 좌표의 범위는 -2..2
const CELLS = 56
const SIZE = 9
const TALL = 3.4
const DOTS = 400                    // 경로 하나에 그리는 점의 최대 수

interface Marker {
    dots: THREE.InstancedMesh
    line: THREE.LineSegments
    ball: THREE.Mesh
}

export interface Trail {
    color: string
    path: Point[]
}

export interface RacePicture {
    objective: Objective
    trails: Trail[]
    now: number                     // 그릴 step 수
}

const build = ({scene, redraw, onPick}: Stage) => {
    const ground = new Surface(CELLS, SIZE)
    scene.add(ground.mesh)
    for (const [text, x, z] of [["θ1", 0, SIZE / 2 + 0.6], ["θ2", SIZE / 2 + 0.6, 0]] as const) {
        const sprite = label(text, 0.6)
        sprite.position.set(x, 0, z)
        scene.add(sprite)
    }
    let shown: Objective | null = null
    let top = 1
    // 최솟값 부근의 차이가 보이도록 제곱근을 높이로 쓴다.
    const height = (v: number) => TALL * Math.sqrt(Math.min(Math.max(v, 0) / top, 1))
    const markers = new Map<string, Marker>()
    const marker = (color: string): Marker => {
        const old = markers.get(color)
        if (old) return old
        const material = () => new THREE.MeshLambertMaterial({color})
        const made = {
            dots: new THREE.InstancedMesh(new THREE.SphereGeometry(0.055, 10, 8), material(), DOTS),
            line: segments([], color), ball: new THREE.Mesh(new THREE.SphereGeometry(0.17, 20, 14), material()),
        }
        made.dots.frustumCulled = made.line.frustumCulled = false
        scene.add(made.dots, made.line, made.ball)
        markers.set(color, made)
        return made
    }
    return {
        paint: ({objective, trails, now}: RacePicture) => {
            if (shown !== objective) {
                shown = objective
                const values = Array.from(ground.heights, (_, i) => {
                    const [a, b] = ground.coordinate(i)
                    return objective.value(a * REACH, b * REACH)
                })
                // 가장 높은 모서리 하나가 나머지를 납작하게 만들지 않게 한다.
                top = [...values].sort((a, b) => a - b)[Math.floor(values.length * 0.93)]
                ground.paint((i) => height(values[i]), (i) => heat(0.12 + 0.88 * height(values[i]) / TALL))
            }
            trails.forEach(({color, path}) => {
                const {dots, line, ball} = marker(color)
                const inside = path.slice(0, now + 1).filter(([x, y]) => Math.max(Math.abs(x), Math.abs(y)) <= REACH).slice(0, DOTS)
                const points = inside.map(([x, y]) => new THREE.Vector3(x / REACH * SIZE / 2, height(objective.value(x, y)) + 0.07, -y / REACH * SIZE / 2))
                points.forEach((p, i) => dots.setMatrixAt(i, new THREE.Matrix4().makeTranslation(p)))
                dots.count = points.length
                dots.instanceMatrix.needsUpdate = true
                redrawSegments(line, points.slice(1).flatMap((p, i) => [points[i], p]))
                // 범위를 벗어난 경로에는 현재 위치를 표시하지 않는다.
                const [x, y] = path[Math.min(now, path.length - 1)]
                ball.visible = Math.max(Math.abs(x), Math.abs(y)) <= REACH
                if (ball.visible) ball.position.copy(points[points.length - 1])
            })
            redraw()
        },
        listen: (use: (start: Point) => void) => onPick(() => [ground.mesh], ({point}) => {
            const clamp = (v: number) => Math.min(Math.max(v / (SIZE / 2) * REACH, -REACH), REACH)
            use([clamp(point.x), clamp(-point.z)])
        }),
    }
}

const SurfaceRaceView = ({picture, onStart}: {picture: RacePicture; onStart: (start: Point) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [4, 11, 12.5], target: [0, 0.8, 0]}, build)
    useEffect(() => handle?.listen(onStart), [handle, onStart])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Paths of the optimizers on a surface in 3D", "곡면 위에서 optimizer가 지나는 경로를 나타낸 3D 그림")}/>
}

export default SurfaceRaceView
