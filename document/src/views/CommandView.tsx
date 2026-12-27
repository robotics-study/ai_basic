import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {addBars, addPipes, empty, frame, onPlane, Plane, Prediction, rod, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {label, signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

// 한 출력 step의 cross-attention. 단어마다 한 줄이고, 왼쪽에서 오른쪽으로 계산이 진행된다.

export interface AttentionStep {
    words: string[]
    states: Float64Array[]          // 단어마다 encoder state 하나
    weights: Float64Array
    query: Float64Array             // 이전 decoder state
    context: Float64Array
    state: Float64Array
    predictions: Prediction[]
}

const HEIGHT = 9.6
const TOP = 5.2
const [WORD, STATE, WEIGHT] = [-10.6, -7, -3.4]
const CONTEXT: Plane = {x: 2.4, y: 1.6, side: 2.8}
const QUERY: Plane = {x: -7, y: -6.6, side: 2.2}
const DECODER: Plane = {x: 6, y: -1.6, side: 2.6}

const build = (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const squares = [CONTEXT, QUERY, DECODER].map((p) => {
        const tile = new Tile(8, 8, p.side)
        stand(tile.mesh, p)
        scene.add(tile.mesh)
        return tile
    })
    scene.add(titleAbove(CONTEXT, "context c(t)"), titleAbove(DECODER, "decoder s(t)"), titleAbove(QUERY, "query: s(t-1)"))
    const heads: Array<[string, number]> = [["words", WORD], ["encoder states", STATE], ["weights", WEIGHT + 0.6]]
    for (const [text, x] of heads) {
        const title = label(text, 0.6)
        title.position.set(x, TOP + 0.75, 0)
        scene.add(title)
    }
    addPipes(stage, [
        {path: [[-5.9, -6.6, 0], [-2.6, -6.6, 0], [-2.6, -4.9, 0]], color: "#6366f1", stage: 0},
        {path: [[3.6, 1.6, 0], [4.5, 1.6, 0], [4.5, -1.2, 0], [4.8, -1.2, 0]], color: "#c9a227", stage: 2},
        {path: [[7.2, -1.6, 0], [9, -1.6, 0]], color: "#10b981", stage: 3},
        {path: [[6, -3, 0], [6, -8.4, 0], [-9.2, -8.4, 0], [-9.2, -6.6, 0], [-8.1, -6.6, 0]], color: "#6366f1"},
    ])
    const next = label("next step", 0.55)
    next.position.set(1.8, -7.9, 0)
    scene.add(next)
    const paintBars = addBars(scene, 9.9, 0)
    const rows = new THREE.Group()
    const marks = new THREE.Group()
    scene.add(rows, marks)
    let tiles: Tile[] = []
    let planes: Plane[] = []

    return {
        paint: ({words, states, weights, query, context, state, predictions}: AttentionStep) => {
            empty(rows)
            const pitch = Math.min(1.05, HEIGHT / words.length)
            planes = words.map((_, j) => ({x: STATE, y: TOP - (j + 0.5) * pitch, side: 3, height: 0.74 * pitch}))
            tiles = words.map((word, j) => {
                const tile = new Tile(16, 4, planes[j].side, planes[j].height)
                stand(tile.mesh, planes[j])
                tile.paint(states[j], signed)
                const {y} = planes[j]
                const name = label(word, 0.62 * pitch + 0.08, weights[j] > 0.2 ? "#eab308" : "#8b9bb4")
                name.position.set(WORD, y, 0)
                const share = weights[j]
                const bar = new THREE.Mesh(new THREE.BoxGeometry(0.05 + 2.2 * share, 0.5 * pitch, 0.4),
                    new THREE.MeshLambertMaterial({color: "#eab308"}))
                bar.position.set(WEIGHT + (0.05 + 2.2 * share) / 2, y, 0)
                rows.add(tile.mesh, name, bar)
                const paint = () => new THREE.MeshLambertMaterial({color: "#eab308", transparent: true, opacity: 0.12 + 0.88 * share})
                const end = new THREE.Vector3(CONTEXT.x - 1.1, CONTEXT.y, 0)
                rows.add(rod(new THREE.Vector3(STATE + 1.2, y, 0), new THREE.Vector3(WEIGHT - 0.1, y, 0), 0.015 + 0.09 * share, paint()),
                    rod(new THREE.Vector3(WEIGHT + 0.1 + 2.2 * share, y, 0), end, 0.015 + 0.09 * share, paint()))
                return tile
            })
            ;[context, query, state].forEach((x, i) => {
                const top = Math.max(...x.map(Math.abs), 1)
                squares[i].paint(x.map((v) => v / top), signed)
            })
            paintBars(predictions)
            redraw()
        },
        mark: (word: number) => {
            empty(marks)
            if (planes[word]) marks.add(segments(frame(planes[word], 0, 0, 1, 1), "#f59e0b"),
                segments([onPlane(QUERY, 0.5, 0), new THREE.Vector3(WEIGHT, planes[word].y, 0)], "#6366f1", 0.7))
            redraw()
        },
        listen: (use: (word: number) => void) => onPick(() => tiles.map((x) => x.mesh), (hit) => {
            use(tiles.findIndex((x) => x.mesh === hit.object))
        }),
    }
}

const CommandView = ({step, word, onPick}: {step: AttentionStep; word: number; onPick: (word: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-6, 4.5, 28], target: [0.4, -1.3, 0], fov: 30}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(step), [handle, step])
    useEffect(() => void handle?.mark(word), [handle, word, step])
    return <StageBox box={box} error={error} move={move}
                     label={t("Cross-attention at one output step in 3D", "한 출력 step의 cross-attention을 나타낸 3D 그림")}/>
}

export default CommandView
