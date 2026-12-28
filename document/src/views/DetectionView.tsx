import {useEffect} from "react"
import * as THREE from "three"
import {Maps} from "../engine/cnn"
import {CLASSES, DetectorTrace, STRIDE} from "../engine/detection"
import {SHAPES} from "../engine/scenes"
import {Box, SIZE} from "../engine/shapes"
import {useTr} from "../i18n"
import {addPipes, empty, frame, onPlane, Plane, redrawSegments, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export const KIND_COLORS = ["#f472b6", "#22d3ee", "#a3e635", "#fb923c"]

export interface Location {
    kind: number
    row: number
    col: number
}

export interface Drawn {
    box: Box
    color: string
}

export interface DetectionPicture {
    image: Float64Array
    trace: DetectorTrace
    boxes: Drawn[]
    truth: Box[]                // 비어 있으면 그리지 않는다
    picked: Location
    own: Box                    // 선택한 위치가 예측한 box
}

const IMAGE: Plane = {x: -11, y: 0, side: 4.8}
const EARLY: Plane = {x: -5.6, y: 0, side: 3.6}
const LATE: Plane = {x: -1, y: 0, side: 4.2, height: 3.15}
const OUTPUT: Plane = {x: 9.6, y: 0, side: 5.4}
const SCORE = Array.from({length: CLASSES}, (_, k): Plane => ({x: 3.6, y: 3.9 - 2.6 * k, side: 2}))
const FIELD = 51                // 출력 layer의 receptive field의 폭

// map 여러 장을 바둑판처럼 이어 붙인다.
export const montage = ({maps, size, data}: Maps, across: number): Float64Array => {
    const out = new Float64Array(data.length)
    const top = data.reduce((a, v) => Math.max(a, v), 1e-6)
    data.forEach((v, i) => {
        const m = Math.floor(i / size / size)
        const [row, col] = [Math.floor(i / size) % size, i % size]
        out[(Math.floor(m / across) * size + row) * across * size + (m % across) * size + col] = v / top
    })
    if (maps % across) throw new Error("the maps do not fill the rectangle")
    return out
}

export const paintImage = (tile: Tile, image: Float64Array) => {
    const n = tile.rows * tile.cols
    tile.paint(Array.from({length: n}, (_, i) => i), (i) =>
        [0, 1, 2].map((c) => 255 * Math.min(Math.max(image[c * n + i], 0), 1)) as [number, number, number])
}

// 이미지 밖으로 나간 부분은 경계에서 자른다.
const onImage = (p: Plane, [left, top, right, bottom]: Box): THREE.Vector3[] => {
    const cut = (v: number) => Math.min(Math.max(v / SIZE, 0), 1)
    return frame(p, cut(left), cut(top), cut(right), cut(bottom))
}

const build = (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const place = (tile: Tile, plane: Plane, title: string, color?: string) => {
        stand(tile.mesh, plane)
        const name = color ? label(title, 0.5, color) : titleAbove(plane, title, 0.55)
        if (color) name.position.set(plane.x, plane.y + plane.side / 2 + 0.28, 0)
        scene.add(tile.mesh, name)
        return tile
    }
    const image = place(new Tile(SIZE, SIZE, IMAGE.side), IMAGE, "image 64×64")
    const early = place(new Tile(128, 128, EARLY.side), EARLY, "16 maps, 32×32")
    const late = place(new Tile(128, 96, LATE.side, LATE.height), LATE, "48 maps, 16×16")
    const scores = SCORE.map((p, k) => place(new Tile(SIZE / STRIDE, SIZE / STRIDE, p.side), p, SHAPES[k], KIND_COLORS[k]))
    const output = place(new Tile(SIZE, SIZE, OUTPUT.side), OUTPUT, "boxes")
    addPipes(stage, [
        {path: [[-8.6, 0, 0], [-7.5, 0, 0]], color: "#6366f1", stage: 0},
        {path: [[-3.7, 0, 0], [-2.7, 0, 0]], color: "#6366f1", stage: 1},
        {path: [[1.1, 0, 0], [2.3, 0, 0]], color: "#6366f1", stage: 2},
        {path: [[5.1, 0, 0], [6.6, 0, 0]], color: "#6366f1", stage: 3},
    ])
    const marks = segments([], "#f59e0b")
    marks.frustumCulled = false
    const boxes = new THREE.Group()
    scene.add(marks, boxes)
    return {
        paint: ({image: pixels, trace, boxes: drawn, truth, picked: {kind, row, col}, own}: DetectionPicture) => {
            paintImage(image, pixels)
            paintImage(output, pixels)
            early.paint(montage(trace.layers.c2, 4), heat)
            late.paint(montage(trace.layers.c7, 8), heat)
            const n = trace.p.size
            scores.forEach((tile, k) => tile.paint(trace.p.data, (v) => heat(Math.sqrt(v)), k * n * n))
            empty(boxes)
            boxes.add(segments(truth.flatMap((b) => onImage(OUTPUT, b)), "#ffffff", 0.75))
            for (const color of new Set(drawn.map((b) => b.color))) {
                // 선의 굵기는 1픽셀로 고정되므로, 조금 떨어진 선을 하나 더 그려 굵게 보이게 한다.
                const edges = drawn.filter((b) => b.color === color).flatMap(({box}) => [
                    ...onImage(OUTPUT, box), ...onImage(OUTPUT, box.map((v, i) => v + (i < 2 ? 0.35 : -0.35)) as Box)])
                boxes.add(segments(edges, color))
            }
            const [x, y] = [STRIDE * (col + 0.5), STRIDE * (row + 0.5)]
            const at = (p: Plane, u: number, v: number) => onPlane(p, Math.min(Math.max(u / SIZE, 0), 1), Math.min(Math.max(v / SIZE, 0), 1), 0.05)
            const cell = frame(SCORE[kind], col / n, row / n, (col + 1) / n, (row + 1) / n)
            redrawSegments(marks, [
                ...cell, ...onImage(IMAGE, [x - FIELD / 2, y - FIELD / 2, x + FIELD / 2, y + FIELD / 2]),
                ...onImage(IMAGE, [x - STRIDE / 2, y - STRIDE / 2, x + STRIDE / 2, y + STRIDE / 2]),
                ...onImage(OUTPUT, own), at(OUTPUT, own[0], y), at(OUTPUT, own[2], y), at(OUTPUT, x, own[1]), at(OUTPUT, x, own[3]),
                onPlane(SCORE[kind], (col + 0.5) / n, (row + 0.5) / n), at(OUTPUT, x, y),
            ])
            redraw()
        },
        listen: (use: (at: Location) => void) => onPick(() => scores.map((s) => s.mesh), ({object, uv}) => {
            const kind = scores.findIndex((s) => s.mesh === object)
            if (uv && kind >= 0) use({kind, ...scores[kind].cell(uv)})
        }),
    }
}

const DetectionView = ({picture, onPick}: {picture: DetectionPicture; onPick: (at: Location) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-3, 2, 26], target: [-0.2, 0.2, 0]}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Feature maps, class probabilities and predicted boxes of the detector in 3D", "Detector의 feature map, class 확률, 예측한 box를 나타낸 3D 그림")}/>
}

export default DetectionView
