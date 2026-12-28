import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {empty} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {label} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export interface Path {
    text: string
    probabilities: number[]
    right: boolean[]            // 글자마다 풀이의 정답과 같은가
}

export interface ReasoningPicture {
    paths: Path[]
    picked: number
    tally: Array<{name: string; count: number; right: boolean}>
}

const COLORS = {right: "#0ea5c6", wrong: "#f43f5e", dim: "#94a3b8"}
const WIDTH = 13                // 글자 전체가 차지하는 가로 길이
const LEFT = -9.5
const DEPTH = 7                 // sample 전체가 차지하는 깊이
const TALL = 1.7                // 확률 1의 높이

const build = ({scene, redraw, onPick}: Stage) => {
    const body = new THREE.Group()
    scene.add(body)
    let boxes: THREE.InstancedMesh | null = null
    let columns = 1
    return {
        paint: ({paths, picked, tally}: ReasoningPicture) => {
            empty(body)
            boxes = null
            if (paths.length) {
                columns = paths[0].text.length
                const [w, d] = [WIDTH / columns, Math.min(DEPTH / paths.length, 0.6)]
                const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshLambertMaterial({color: "#ffffff"}), paths.length * columns)
                const place = new THREE.Matrix4()
                const shade = new THREE.Color()
                paths.forEach(({probabilities, right}, r) => probabilities.forEach((p, c) => {
                    const tall = 0.04 + TALL * p
                    place.makeScale(w * 0.82, tall, d * 0.7).setPosition(LEFT + (c + 0.5) * w, tall / 2, ((paths.length - 1) / 2 - r) * d)
                    mesh.setMatrixAt(r * columns + c, place)
                    shade.set(right[c] ? COLORS.right : COLORS.wrong)
                    if (r !== picked) shade.lerp(new THREE.Color(COLORS.dim), 0.35)
                    mesh.setColorAt(r * columns + c, shade)
                }))
                body.add(mesh)
                boxes = mesh
                const front = (paths.length - 1) / 2 * d + 1
                const chosen = paths[picked];
                [...chosen.text].forEach((c, i) => {
                    const tag = label(c, Math.min(0.62, 2.1 * w), chosen.right[i] ? COLORS.right : COLORS.wrong)
                    tag.position.set(LEFT + (i + 0.5) * w, 0.1, front)
                    body.add(tag)
                })
            }
            // 오른쪽 막대는 답마다 얻은 표의 수를 나타낸다.
            const most = Math.max(1, ...tally.map((v) => v.count))
            tally.forEach(({name, count, right}, i) => {
                const y = 3.4 - i * 0.8
                const long = 0.05 + 3.2 * count / most
                const bar = new THREE.Mesh(new THREE.BoxGeometry(long, 0.42, 0.42), new THREE.MeshLambertMaterial({color: right ? COLORS.right : COLORS.wrong}))
                bar.position.set(7.4 + long / 2, y, 0)
                const tag = label(`${name}  ${count}`, 0.6)
                tag.position.set(7.2 - tag.scale.x / 2, y, 0)
                body.add(bar, tag)
            })
            redraw()
        },
        listen: (choose: (row: number) => void) => onPick(() => (boxes ? [boxes] : []), ({instanceId}) => {
            if (instanceId !== undefined) choose(Math.floor(instanceId / columns))
        }),
    }
}

const ReasoningView = ({picture, onChoose}: {picture: ReasoningPicture; onChoose: (row: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [0, 11, 21], target: [0.6, 0.7, 0]}, build)
    useEffect(() => void handle?.paint(picture), [handle, picture])
    useEffect(() => handle?.listen(onChoose), [handle, onChoose])
    return <StageBox box={box} error={error} move={move}
                     label={t("Every character of every sampled solution with its probability, and the number of votes of each answer", "Sampling한 풀이의 글자별 확률과 답마다 얻은 표의 수")}/>
}

export default ReasoningView
