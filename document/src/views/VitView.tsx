import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {addBars, addPipes, empty, frame, onPlane, Plane, Prediction, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export const SIDE = 28              // 입력 이미지의 한 변
export const GRID = 7               // 한 변의 patch 수
export const BLOCKS = 3
export const HEADS = 4

export interface MapCell {
    block: number
    head: number
    source: number                  // sequence의 위치. 0은 class token이고 patch p의 위치는 p + 1이다
}

export interface VitPicture {
    image: ArrayLike<number>
    weights: Float64Array[][][]     // [block][head][reader][source]
    reader: number                  // attention을 읽는 위치
    cell: MapCell
    predictions: Prediction[]
}

const IMAGE: Plane = {x: -10.2, y: 0, side: 5}
const MAP = 2
const planeOf = (block: number, head: number): Plane => ({x: -3.6 + 4 * block, y: 3.9 - 2.6 * head, side: MAP})
// Class token에 대한 weight는 map의 왼쪽 위에 칸 하나로 따로 그린다.
const tokenOf = (block: number, head: number): Plane => {
    const {x, y} = planeOf(block, head)
    return {x: x - 1.15, y: y + MAP / 2 - MAP / GRID / 2, side: MAP / GRID}
}
const READER = "#f43f5e"
const CHOSEN = "#f59e0b"

const centerOf = (plane: Plane, patch: number, lift = 0.05) =>
    onPlane(plane, (patch % GRID + 0.5) / GRID, (Math.floor(patch / GRID) + 0.5) / GRID, lift)
const frameOf = (plane: Plane, patch: number) => {
    const [r, c] = [Math.floor(patch / GRID), patch % GRID]
    return frame(plane, c / GRID, r / GRID, (c + 1) / GRID, (r + 1) / GRID)
}

const build = (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const place = (tile: Tile, plane: Plane) => {
        stand(tile.mesh, plane)
        scene.add(tile.mesh)
        return tile
    }
    const picture = place(new Tile(SIDE, SIDE, IMAGE.side), IMAGE)
    scene.add(titleAbove(IMAGE, "patches", 0.55))
    for (let i = 1; i < GRID; i++) {
        scene.add(segments([onPlane(IMAGE, i / GRID, 0), onPlane(IMAGE, i / GRID, 1), onPlane(IMAGE, 0, i / GRID), onPlane(IMAGE, 1, i / GRID)], "#94a3b8", 0.7))
    }
    const each = <V,>(make: (block: number, head: number) => V): V[][] =>
        Array.from({length: BLOCKS}, (_, b) => Array.from({length: HEADS}, (_, h) => make(b, h)))
    const maps = each((b, h) => place(new Tile(GRID, GRID, MAP), planeOf(b, h)))
    const tokens = each((b, h) => place(new Tile(1, 1, MAP / GRID), tokenOf(b, h)))
    for (let b = 0; b < BLOCKS; b++) scene.add(titleAbove(planeOf(b, 0), `block ${b + 1}`, 0.55))
    for (let h = 0; h < HEADS; h++) {
        const name = label(`head ${h + 1}`, 0.42)
        // 선택한 칸과 patch를 잇는 선이 지나지 않는 오른쪽에 적는다.
        const {x, y} = planeOf(BLOCKS - 1, h)
        name.position.set(x + 1.95, y - 0.2, 0)
        scene.add(name)
    }
    for (const plane of maps.flatMap((block, b) => block.map((_, h) => planeOf(b, h)))) scene.add(segments(frame(plane, 0, 0, 1, 1), "#64748b", 0.6))
    addPipes(stage, [
        {path: [[-8.1, 0, 0], [-6.7, 0, 0]], color: "#6366f1", stage: 0},
        ...[0, 1].map((b) => ({path: [[-2.6 + 4 * b, 0, 0], [-1.3 + 4 * b, 0, 0]] as Array<[number, number, number]>, color: "#6366f1", stage: 1 + b})),
        {path: [[5.6, 0, 0], [6.9, 0, 0]], color: "#6366f1", stage: 3},
    ])
    const marks = new THREE.Group()
    scene.add(marks)
    const bars = addBars(scene, 8, 1.4, "class")
    return {
        paint: ({image, weights, reader, cell, predictions}: VitPicture) => {
            picture.paint(image, heat)
            weights.forEach((block, b) => block.forEach((head, h) => {
                const row = head[reader]
                // 한 행의 합은 1이다. Map마다 최댓값을 가장 밝은 색으로 칠한다.
                const top = Math.max(...row, 1e-12)
                maps[b][h].paint(row, (v) => heat(v / top), 1)
                tokens[b][h].paint(row, (v) => heat(v / top))
            }))
            empty(marks)
            const chosen = planeOf(cell.block, cell.head)
            marks.add(segments(frame(chosen, -0.02, -0.02, 1.02, 1.02), CHOSEN))
            if (reader > 0) marks.add(segments(frameOf(IMAGE, reader - 1), READER))
            if (cell.source > 0) {
                marks.add(segments(frameOf(chosen, cell.source - 1), "#ffffff"), segments(frameOf(IMAGE, cell.source - 1), CHOSEN),
                    segments([centerOf(IMAGE, cell.source - 1), centerOf(chosen, cell.source - 1)], CHOSEN, 0.8))
            } else marks.add(segments(frame(tokenOf(cell.block, cell.head), 0, 0, 1, 1), "#ffffff"))
            bars(predictions)
            redraw()
        },
        listen: (onReader: (patch: number) => void, onCell: (cell: MapCell) => void) =>
            onPick(() => [picture.mesh, ...maps.flat().map((x) => x.mesh), ...tokens.flat().map((x) => x.mesh)], ({object, uv}) => {
                if (!uv) return
                if (object === picture.mesh) {
                    const {row, col} = picture.cell(uv)
                    onReader(Math.floor(row * GRID / SIDE) * GRID + Math.floor(col * GRID / SIDE))
                    return
                }
                maps.forEach((block, b) => block.forEach((tile, h) => {
                    if (tile.mesh === object) {
                        const {row, col} = tile.cell(uv)
                        onCell({block: b, head: h, source: 1 + row * GRID + col})
                    }
                    if (tokens[b][h].mesh === object) onCell({block: b, head: h, source: 0})
                }))
            }),
    }
}

interface VitViewProps {
    picture: VitPicture
    onReader: (patch: number) => void
    onCell: (cell: MapCell) => void
}

const VitView = ({picture, onReader, onCell}: VitViewProps) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-2.2, 1.6, 23], target: [-0.7, 0.3, 0]}, build)
    useEffect(() => handle?.listen(onReader, onCell), [handle, onReader, onCell])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Patches of the input and the attention maps of every block and head", "입력의 patch와 모든 block, head의 attention map")}/>
}

export default VitView
