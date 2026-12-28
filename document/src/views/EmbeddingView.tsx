import {useEffect} from "react"
import * as THREE from "three"
import {Vectors} from "../engine/embeddings"
import {useTr} from "../i18n"
import {empty, rod, segments} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {label} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export interface Mark {
    word: number
    color: string
}

export interface EmbeddingPicture {
    vectors: Vectors
    marks: Mark[]                               // 이름을 적는 단어. 첫 단어에서 나머지로 선을 긋는다
    arrows: Array<[Float64Array, Float64Array, string]>  // 세 축에 대한 좌표로 나타낸 화살표
    star: boolean                               // 첫 단어와 나머지를 선으로 잇는가
}

const REACH = 5                                 // 축에서 가장 먼 단어까지의 거리

const build = ({scene, redraw, onPick}: Stage) => {
    let dots: THREE.InstancedMesh | null = null
    let scale = 1
    const marks = new THREE.Group()
    scene.add(marks)
    const axis = segments([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]]
        .map(([x, y, z]) => new THREE.Vector3(x, y, z).multiplyScalar(REACH)), "#8b9bb4", 0.5)
    scene.add(axis)
    for (const [text, x, y, z] of [["axis 1", REACH + 0.7, 0, 0], ["axis 2", 0, REACH + 0.3, 0], ["axis 3", 0, 0, REACH + 0.6]] as const) {
        const name = label(text, 0.4)
        name.position.set(x, y, z)
        scene.add(name)
    }
    const at = (p: ArrayLike<number>) => new THREE.Vector3(p[0], p[1], p[2]).multiplyScalar(scale)
    return {
        load: ({points}: Vectors) => {
            // 앞의 두 자리는 <unk>와 문장 부호이므로 그대로 두되 배율은 모든 단어로 정한다.
            scale = REACH / Math.max(...points.flatMap((p) => [...p].map(Math.abs)))
            dots = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(0.045, 0), new THREE.MeshLambertMaterial({color: "#94a3b8"}), points.length)
            points.forEach((p, i) => dots!.setMatrixAt(i, new THREE.Matrix4().setPosition(at(p))))
            scene.add(dots)
            redraw()
        },
        paint: ({vectors, marks: shown, arrows, star}: EmbeddingPicture) => {
            empty(marks)
            const places = shown.map(({word}) => at(vectors.points[word]))
            const center = places.reduce((sum, p) => sum.add(p), new THREE.Vector3()).divideScalar(Math.max(places.length, 1))
            // 가까운 단어들의 이름이 겹치지 않도록 높이 순서로 간격을 벌려 적고 점과 선으로 잇는다.
            const order = [...places.keys()].sort((a, b) => places[a].y - places[b].y)
            const heights: number[] = []
            order.forEach((i, k) => heights[i] = k ? Math.max(places[i].y + 0.25, heights[order[k - 1]] + 0.62) : places[i].y + 0.25)
            const shift = (heights[order[order.length - 1]] - places[order[order.length - 1]]?.y - 0.25) / 2 || 0
            shown.forEach(({word, color}, i) => {
                const ball = new THREE.Mesh(new THREE.SphereGeometry(i ? 0.11 : 0.15, 18, 12), new THREE.MeshLambertMaterial({color}))
                ball.position.copy(places[i])
                const name = label(vectors.names[word], 0.6, color)
                name.position.set(places[i].x + Math.sign(places[i].x - center.x || 1) * (0.5 + name.scale.x / 2), heights[i] - shift, places[i].z)
                const foot = name.position.clone()
                foot.x -= Math.sign(places[i].x - center.x || 1) * name.scale.x / 2
                // 수많은 점에 이름이 가려지지 않게 한다.
                name.material.depthTest = false
                name.renderOrder = 1
                marks.add(ball, name, segments([places[i], foot], color, 0.5))
                if (star && i) marks.add(segments([places[0], places[i]], "#94a3b8", 0.8))
            })
            for (const [from, to, color] of arrows) {
                const [a, b] = [at(from), at(to)]
                if (a.distanceTo(b) < 1e-6) continue
                marks.add(rod(a, b, 0.035, new THREE.MeshLambertMaterial({color})))
                const tip = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.3, 14), new THREE.MeshLambertMaterial({color}))
                const way = b.clone().sub(a).normalize()
                tip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), way)
                tip.position.copy(b).addScaledVector(way, -0.15)
                marks.add(tip)
            }
            redraw()
        },
        listen: (choose: (word: number) => void) => onPick(() => (dots ? [dots] : []), (hit) => {
            if (hit.instanceId !== undefined) choose(hit.instanceId)
        }),
    }
}

const EmbeddingView = ({picture, onChoose}: {picture: EmbeddingPicture; onChoose: (word: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [7, 3.5, 13.5], target: [0, -0.4, 0]}, build)
    const {vectors} = picture
    useEffect(() => void handle?.load(vectors), [handle, vectors])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    useEffect(() => handle?.listen(onChoose), [handle, onChoose])
    return <StageBox box={box} error={error} move={move}
                     label={t("Word vectors projected to the three directions of largest variance", "분산이 가장 큰 세 방향으로 projection한 word vector")}/>
}

export default EmbeddingView
