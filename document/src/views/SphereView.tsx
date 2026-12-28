import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {empty, redrawSegments, segments} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {label} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"
import {CLASS_COLORS} from "./VaeView"

const RADIUS = 4

export interface SpherePicture {
    points: Float64Array[]          // 단위 벡터
    others: Float64Array[]          // 같은 이미지의 두 번째 view
    labels: number[]
    picked: number
    negative: number                // 선택한 이미지의 후보 중 가장 비슷한 다른 이미지
    drawn: Float64Array | null      // 직접 그린 숫자의 embedding
}

const at = (p: ArrayLike<number>, r = RADIUS) => new THREE.Vector3(p[0], p[1], p[2]).multiplyScalar(r)

// 구면 위의 두 점을 잇는 큰 원의 호. 반대편에 있는 두 점은 방향이 정해지지 않으므로 직선으로 잇는다.
const arc = (a: ArrayLike<number>, b: ArrayLike<number>): THREE.Vector3[] => {
    const [from, to] = [at(a, 1), at(b, 1)]
    const straight = from.clone().add(to).length() < 0.05
    const place = (s: number) => {
        const p = from.clone().lerp(to, s)
        return straight ? p.multiplyScalar(RADIUS) : p.setLength(RADIUS * 1.01)
    }
    return Array.from({length: 16}, (_, i) => [place(i / 16), place((i + 1) / 16)]).flat()
}

const build = ({scene, redraw, onPick}: Stage) => {
    // 뒤쪽의 점도 보이도록 구를 투명하게 둔다.
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(RADIUS * 0.985, 40, 28),
        new THREE.MeshLambertMaterial({color: "#64748b", transparent: true, opacity: 0.22, depthWrite: false})))
    const circles: THREE.Vector3[] = []
    for (let k = -2; k <= 2; k++) for (let i = 0; i < 64; i++) for (const j of [i, i + 1]) {
        const [turn, tilt] = [j / 32 * Math.PI, k * Math.PI / 6]
        circles.push(at([Math.cos(turn) * Math.cos(tilt), Math.sin(tilt), Math.sin(turn) * Math.cos(tilt)]))
    }
    for (let k = 0; k < 6; k++) for (let i = 0; i < 64; i++) for (const j of [i, i + 1]) {
        const [turn, along] = [k / 6 * Math.PI, j / 32 * Math.PI]
        circles.push(at([Math.cos(along) * Math.cos(turn), Math.sin(along), Math.cos(along) * Math.sin(turn)]))
    }
    scene.add(segments(circles, "#94a3b8", 0.28))
    const cloud = (radius: number) => {
        const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(radius, 12, 8), new THREE.MeshLambertMaterial(), 400)
        mesh.frustumCulled = false
        scene.add(mesh)
        return mesh
    }
    const dots = cloud(0.11)
    const small = cloud(0.055)
    const ties = segments([], "#94a3b8", 0.55)
    ties.frustumCulled = false
    const marks = new THREE.Group()
    scene.add(ties, marks)
    const fill = (mesh: THREE.InstancedMesh, points: Float64Array[], labels: number[]) => {
        mesh.count = Math.min(points.length, 400)
        for (let i = 0; i < mesh.count; i++) {
            mesh.setMatrixAt(i, new THREE.Matrix4().setPosition(at(points[i])))
            mesh.setColorAt(i, new THREE.Color(CLASS_COLORS[labels[i]]))
        }
        mesh.instanceMatrix.needsUpdate = true
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
        // 누른 점을 찾는 계산이 이 경계를 쓴다.
        mesh.computeBoundingSphere()
    }
    const mark = (p: ArrayLike<number>, color: string) => {
        const ball = new THREE.Mesh(new THREE.SphereGeometry(0.17, 16, 12), new THREE.MeshLambertMaterial({color}))
        ball.position.copy(at(p))
        marks.add(ball)
    }
    // 점들이 한곳에 모이면 이름이 겹치므로, 이름은 모두 점 i의 위쪽에 줄을 나누어 적는다.
    const write = (p: ArrayLike<number>, lines: Array<[string, string]>) => lines.forEach(([text, color], k) => {
        const name = label(text, 0.42, color)
        name.position.copy(at(p, RADIUS + 0.35)).add(new THREE.Vector3(0, 0.75 + 0.55 * (lines.length - 1 - k), 0))
        name.material.depthTest = false
        name.renderOrder = 1
        marks.add(name)
    })
    return {
        paint: ({points, others, labels, picked, negative, drawn}: SpherePicture) => {
            fill(dots, points, labels)
            fill(small, others, labels)
            redrawSegments(ties, points.flatMap((p, i) => arc(p, others[i])))
            empty(marks)
            mark(points[picked], "#f43f5e")
            mark(others[picked], "#0891b2")
            mark(others[negative], "#d97706")
            if (drawn) mark(drawn, "#7c3aed")
            write(points[picked], [["i", "#f43f5e"], ["positive", "#0891b2"], ["hardest negative", "#d97706"]])
            if (drawn) write(drawn, [["drawing", "#7c3aed"]])
            marks.add(segments(arc(points[picked], others[picked]), "#0891b2"), segments(arc(points[picked], others[negative]), "#d97706"))
            redraw()
        },
        listen: (use: (i: number) => void) => onPick(() => [dots], ({instanceId}) => {
            if (instanceId !== undefined) use(instanceId)
        }),
    }
}

const SphereView = ({picture, onChoose}: {picture: SpherePicture; onChoose: (i: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [4, 4, 13]}, build)
    useEffect(() => handle?.listen(onChoose), [handle, onChoose])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Embeddings of test digits on the unit sphere", "단위 구면 위에 나타낸 시험 숫자의 embedding")}/>
}

export default SphereView
