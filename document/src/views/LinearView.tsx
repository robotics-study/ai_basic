import {useEffect} from "react"
import * as THREE from "three"
import {logisticObjective, scores, Step} from "../engine/linear"
import {Points} from "../engine/points"
import {useTr} from "../i18n"
import {empty, segments} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {Surface} from "../ui/surface"
import {heat, label, signed} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export const INPUT_RANGE = 4        // x1, x2는 -4..4
const SIZE = 6.4
const TALL = 2.6                    // 확률 1의 높이
const CELLS = 40
const CLASSES = ["#fb7185", "#22d3ee"]

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

export interface LinearPicture {
    points: Points
    decay: number
    range: number                   // w1, w2는 -range..range
    path: Step[]
}

const build = ({scene, redraw, onPick}: Stage) => {
    const model = new Surface(CELLS, SIZE)
    model.mesh.position.x = -4.3
    model.mesh.material.transparent = true
    model.mesh.material.opacity = 0.8
    const loss = new Surface(CELLS, SIZE)
    loss.mesh.position.x = 4.3
    const [balls, lines] = [new THREE.Group(), new THREE.Group()]
    const now = new THREE.Mesh(new THREE.SphereGeometry(0.15, 20, 14), new THREE.MeshLambertMaterial({color: "#ffffff"}))
    scene.add(model.mesh, loss.mesh, balls, lines, now)
    const tag = (text: string, x: number, y: number, z: number, size = 0.5) => {
        const sprite = label(text, size)
        sprite.position.set(x, y, z)
        scene.add(sprite)
    }
    const front = SIZE / 2 + 0.55
    for (const [centre, a, b, title] of [[-4.3, "x1", "x2", "p(y=1 | x)"], [4.3, "w1", "w2", "J(w)"]] as const) {
        tag(a, centre, -0.1, front)
        tag(b, centre - SIZE / 2 - 0.5, -0.1, 0)
        tag(title, centre, 4, -SIZE / 2, 0.6)
    }

    let shown: {points: Points; decay: number; range: number} | null = null
    let spheres: THREE.Mesh[] = []
    const top = {value: 1}
    const place = (range: number, w: Float64Array, value: number) => {
        const p = loss.on(w[0] / range, w[1] / range, 0.05)
        // 경로의 높이는 곡면의 보간값이 아니라 실제 목적함수의 값으로 정한다.
        p.y = Math.min(value / top.value, 1) * 3.4 + 0.05
        return p
    }
    return {
        paint: ({points, decay, range, path}: LinearPicture) => {
            const {x, y} = points
            const same = shown?.points === points && shown.decay === decay && shown.range === range
            if (!same) {
                shown = {points, decay, range}
                const values = Array.from({length: (CELLS + 1) ** 2}, (_, i) => {
                    const [a, b] = loss.coordinate(i)
                    return logisticObjective([a * range, b * range], x, y, decay).loss
                })
                top.value = Math.max(...values)
                // 최솟값 부근의 모양이 보이도록 색은 제곱근으로 나눈다.
                loss.paint((i) => values[i] / top.value * 3.4, (i) => heat(0.15 + 0.85 * Math.sqrt(values[i] / top.value)))
                empty(balls)
                spheres = Array.from({length: x.rows}, (_, r) => {
                    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.11, 14, 10), new THREE.MeshLambertMaterial({color: CLASSES[y.data[r]]}))
                    ball.position.set(x.data[2 * r] / INPUT_RANGE * SIZE / 2 - 4.3, y.data[r] * TALL, -x.data[2 * r + 1] / INPUT_RANGE * SIZE / 2)
                    balls.add(ball)
                    return ball
                })
            }
            const {w, loss: value} = path[path.length - 1]
            const p = (i: number) => {
                const [a, b] = model.coordinate(i)
                return sigmoid(INPUT_RANGE * (a * w[0] + b * w[1]))
            }
            model.paint((i) => p(i) * TALL, (i) => signed(2 * p(i) - 1))
            empty(lines)
            const residuals = Array.from(scores(x, w), (z, r) => {
                const at = spheres[r].position
                return [at.clone(), new THREE.Vector3(at.x, sigmoid(z) * TALL, at.z)]
            })
            lines.add(segments(residuals.flat(), "#f59e0b", 0.8))
            const norm = Math.hypot(w[0], w[1])
            if (norm > 1e-9) {
                // 경계 w·x = 0을 x 평면의 정사각형 안으로 자른다.
                const reach = INPUT_RANGE / Math.max(Math.abs(w[0]), Math.abs(w[1]))
                const end = (s: number) => new THREE.Vector3(-4.3 - s * w[1] * reach / INPUT_RANGE * SIZE / 2, TALL / 2 + 0.03, -s * w[0] * reach / INPUT_RANGE * SIZE / 2)
                lines.add(segments([end(-1), end(1)], "#facc15"))
            }
            const inside = path.filter((s) => Math.max(Math.abs(s.w[0]), Math.abs(s.w[1])) <= range).map((s) => place(range, s.w, s.loss))
            if (inside.length > 1) lines.add(segments(inside.slice(1).flatMap((q, i) => [inside[i], q]), "#ff5c8a"))
            now.visible = Math.max(Math.abs(w[0]), Math.abs(w[1])) <= range
            now.position.copy(place(range, w, value))
            redraw()
        },
        listen: (flip: (row: number) => void, start: (a: number, b: number) => void) => onPick(() => [...spheres, loss.mesh], (hit) => {
            const row = spheres.findIndex((s) => s === hit.object)
            if (row >= 0) flip(row)
            else start((hit.point.x - 4.3) / (SIZE / 2), -hit.point.z / (SIZE / 2))
        }),
    }
}

const LinearView = ({picture, onFlip, onStart}: {
    picture: LinearPicture; onFlip: (row: number) => void; onStart: (a: number, b: number) => void
}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-3, 11, 17], target: [0, 0.9, 0]}, build)
    useEffect(() => handle?.listen(onFlip, onStart), [handle, onFlip, onStart])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Predicted probability over the input plane and the objective over the two weights in 3D", "입력 평면 위의 예측 확률과 두 weight에 대한 목적함수를 나타낸 3D 그림")}/>
}

export default LinearView
