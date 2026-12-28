import {useEffect} from "react"
import * as THREE from "three"
import {Examples, LARGEST, LENGTH, SCALE, torque} from "../engine/arm"
import {matrix} from "../engine/mlp"
import {useTr} from "../i18n"
import {empty, redrawSegments, rod, segments} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {Surface} from "../ui/surface"
import {label, signed} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

const CELLS = 32
const SIZE = 5.6
const TALL = 1.35                   // 가장 큰 torque의 높이
const TRUE_X = -0.4
const MODEL_X = 6.6
const ARM_X = -6.6
const METER = 3.4                   // 1 m의 길이
const TOP = 1.5                     // 이보다 큰 값은 잘라서 그린다

export type Pose = [number, number]

const PLACES = Array.from({length: (CELLS + 1) ** 2}, (_, i): Pose =>
    [Math.PI * (2 * (i % (CELLS + 1)) / CELLS - 1), Math.PI * (2 * Math.floor(i / (CELLS + 1)) / CELLS - 1)])

// 곡면의 꼭짓점마다 신경망에 넣을 입력
export const GRID = matrix(PLACES.length, 2, PLACES.flatMap(([a, b]) => [a * SCALE, b * SCALE]))

export interface ArmPicture {
    fitted: Float64Array            // GRID에서 계산한 출력
    pose: Pose
    points?: Examples               // 학습 example
}

const build = ({scene, redraw, onPick}: Stage) => {
    const [truth, model] = [new Surface(CELLS, SIZE), new Surface(CELLS, SIZE)]
    truth.mesh.position.x = TRUE_X
    model.mesh.position.x = MODEL_X
    const exact = PLACES.map(([a, b]) => torque(a, b) / LARGEST)
    truth.paint((i) => exact[i] * TALL, (i) => signed(exact[i]))
    const [arm, balls] = [new THREE.Group(), new THREE.Group()]
    scene.add(truth.mesh, model.mesh, arm, balls)
    const tag = (text: string, x: number, y: number, z: number, size = 0.5) => {
        const sprite = label(text, size)
        sprite.position.set(x, y, z)
        scene.add(sprite)
    }
    for (const [x, title] of [[TRUE_X, "torque"], [MODEL_X, "model"]] as const) {
        tag(title, x, 2.6, -SIZE / 2, 0.6)
        tag("q1", x, -TALL - 0.2, SIZE / 2 + 0.6)
        tag("q2", x - SIZE / 2 - 0.4, -TALL - 0.2, 0)
    }
    tag("arm", ARM_X, 2.6, 0, 0.6)
    const steel = () => new THREE.MeshLambertMaterial({color: "#94a3b8"})
    const joint = (at: THREE.Vector3, radius: number, color: string) => {
        const ball = new THREE.Mesh(new THREE.SphereGeometry(radius, 20, 14), new THREE.MeshLambertMaterial({color}))
        ball.position.copy(at)
        return ball
    }
    const marks = [truth, model].map((surface) => ({surface, ball: joint(new THREE.Vector3(), 0.14, "#ff5c8a"), line: segments([], "#ff5c8a")}))
    marks.forEach(({ball, line}) => {
        line.frustumCulled = false
        scene.add(ball, line)
    })
    const place = ([q1, q2]: Pose) => {
        empty(arm)
        const base = new THREE.Vector3(ARM_X, 0, 0)
        const elbow = base.clone().add(new THREE.Vector3(Math.cos(q1), Math.sin(q1), 0).multiplyScalar(LENGTH[0] * METER))
        const hand = elbow.clone().add(new THREE.Vector3(Math.cos(q1 + q2), Math.sin(q1 + q2), 0).multiplyScalar(LENGTH[1] * METER))
        const stand = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.6, 0.35, 28), steel())
        stand.position.set(ARM_X, -2.6, 0)
        // 기둥은 팔의 뒤에 두어 팔이 지나갈 자리를 비운다.
        const back = new THREE.Vector3(0, 0, -0.4)
        arm.add(stand, rod(new THREE.Vector3(ARM_X, -2.5, 0).add(back), base.clone().add(back), 0.12, steel()),
            rod(base.clone().add(back), base, 0.12, steel()),
            rod(base, elbow, 0.13, new THREE.MeshLambertMaterial({color: "#6366f1"})),
            rod(elbow, hand, 0.1, new THREE.MeshLambertMaterial({color: "#22d3ee"})),
            joint(base, 0.22, "#f59e0b"), joint(elbow, 0.18, "#f59e0b"), joint(hand, 0.14, "#e2e8f0"))
    }
    let shown: Examples | undefined
    let placed: Pose | undefined
    return {
        paint: ({fitted, pose, points}: ArmPicture) => {
            const clip = (v: number) => (Number.isFinite(v) ? Math.min(Math.max(v, -TOP), TOP) : 0)
            model.paint((i) => clip(fitted[i]) * TALL, (i) => signed(clip(fitted[i])))
            if (pose !== placed) {
                placed = pose
                place(pose)
            }
            for (const {surface, ball, line} of marks) {
                const p = surface.on(pose[0] / Math.PI, pose[1] / Math.PI, 0.05)
                ball.position.copy(p)
                redrawSegments(line, [p, p.clone().setY(-TALL * TOP)])
            }
            if (points !== shown) {
                shown = points
                empty(balls)
                for (let i = 0; points && i < points.x.rows; i++) for (const x of [TRUE_X, MODEL_X]) {
                    const [a, b] = [points.x.data[2 * i], points.x.data[2 * i + 1]].map((v) => v / SCALE / Math.PI * SIZE / 2)
                    balls.add(joint(new THREE.Vector3(x + a, points.y.data[i] * TALL, -b), 0.1, "#facc15"))
                }
            }
            redraw()
        },
        listen: (use: (pose: Pose) => void) => onPick(() => [truth.mesh, model.mesh], (hit) => {
            const x = hit.object === truth.mesh ? TRUE_X : MODEL_X
            const angle = (v: number) => Math.PI * Math.min(Math.max(v / (SIZE / 2), -1), 1)
            use([angle(hit.point.x - x), angle(-hit.point.z)])
        }),
    }
}

// 관절 각도에 대한 어깨의 중력 torque와, 모델이 학습한 함수.
const ArmView = ({picture, onPose}: {picture: ArmPicture; onPose: (pose: Pose) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [0, 7.6, 16.4], target: [0.6, -0.2, 0], fov: 34}, build)
    useEffect(() => handle?.listen(onPose), [handle, onPose])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("A two-link arm, its shoulder torque over the two joint angles, and the function of the model in 3D",
                         "2-link arm과, 두 관절 각도에 대한 어깨 torque, 모델이 학습한 함수를 나타낸 3D 그림")}/>
}

export default ArmView
