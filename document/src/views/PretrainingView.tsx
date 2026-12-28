import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {addBars, empty, frame, onPlane, Plane, Prediction, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export interface Cell {
    block: number
    reader: number
    source: number
}

export interface PretrainingPicture {
    names: string[]                     // 입력 token
    weights: Float64Array[][]           // [block][reader][source], 한 head의 값
    allowed: (reader: number, source: number) => boolean
    at: number                          // 예측을 읽는 위치
    predictions: Prediction[]
    cell: Cell | null
}

const PLANES: Plane[] = [{x: -5.6, y: 0, side: 5}, {x: 1.2, y: 0, side: 5}]
const BLOCKED: [number, number, number] = [126, 134, 150]       // mask가 막은 칸. heat의 어떤 색과도 다르다

const build = ({scene, redraw, onPick}: Stage) => {
    const body = new THREE.Group()
    const marks = new THREE.Group()
    scene.add(body, marks)
    const bars = addBars(scene, 6.2, 2.2, "blank")
    PLANES.forEach((p, i) => scene.add(titleAbove(p, `block ${i + 1}`, 0.5)))
    let tiles: Tile[] = []
    return {
        paint: ({names, weights, allowed, at, predictions, cell}: PretrainingPicture) => {
            const n = names.length
            empty(body)
            empty(marks)
            tiles = weights.map((block, i) => {
                const tile = new Tile(n, n, PLANES[i].side)
                stand(tile.mesh, PLANES[i])
                const flat = block.flatMap((row, r) => [...row].map((v, s) => (allowed(r, s) ? Math.sqrt(v) : -1)))
                tile.paint(flat, (v) => (v < 0 ? BLOCKED : heat(v)))
                body.add(tile.mesh)
                return tile
            })
            const size = Math.min(0.42, 4.6 / n)
            names.forEach((name, i) => {
                const tag = label(name, size, i === at ? "#f43f5e" : "#8b9bb4")
                const edge = onPlane(PLANES[0], 0, (i + 0.5) / n)
                tag.position.set(edge.x - 0.12 - tag.scale.x / 2, edge.y, edge.z)
                body.add(tag)
            })
            PLANES.forEach((p) => marks.add(segments(frame(p, 0, at / n, 1, (at + 1) / n), "#f43f5e")))
            if (cell && cell.reader < n && cell.source < n) {
                marks.add(segments(frame(PLANES[cell.block], cell.source / n, cell.reader / n, (cell.source + 1) / n, (cell.reader + 1) / n), "#ffffff"))
            }
            // 예측은 마지막 block에서 선택한 위치의 행이 끝나는 곳에서 나온다.
            marks.add(segments([onPlane(PLANES[1], 1, (at + 0.5) / n), new THREE.Vector3(5, 0.9, 0)], "#f43f5e", 0.7))
            bars(predictions)
            redraw()
        },
        listen: (choose: (cell: Cell) => void) => onPick(() => tiles.map((x) => x.mesh), ({object, uv}) => {
            const block = tiles.findIndex((x) => x.mesh === object)
            if (block < 0 || !uv) return
            const {row, col} = tiles[block].cell(uv)
            choose({block, reader: row, source: col})
        }),
    }
}

const PretrainingView = ({picture, onChoose}: {picture: PretrainingPicture; onChoose: (cell: Cell) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [0, 1.5, 17], target: [0.4, 0.4, 0]}, build)
    useEffect(() => void handle?.paint(picture), [handle, picture])
    useEffect(() => handle?.listen(onChoose), [handle, onChoose])
    return <StageBox box={box} error={error} move={move}
                     label={t("Attention weights of both blocks under the mask of the chosen objective, with the prediction for the blank", "선택한 목적함수의 mask에서 두 block의 attention weight와 빈칸에 대한 예측")}/>
}

export default PretrainingView
