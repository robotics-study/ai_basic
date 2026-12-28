import {useEffect} from "react"
import * as THREE from "three"
import {SegmentationTrace, StageName} from "../engine/segmentation"
import {SIZE} from "../engine/shapes"
import {useTr} from "../i18n"
import {addPipes, frame, Plane, redrawSegments, rod, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"
import {montage, paintImage} from "./DetectionView"

export interface SegmentationPicture {
    image: Float64Array
    trace: SegmentationTrace
    output: Float64Array            // (3, 64, 64)인 그림
    skip: boolean
    picked: {row: number; col: number}
}

const IMAGE: Plane = {x: -11.4, y: 3, side: 4.2}
const OUTPUT: Plane = {x: 11.4, y: 3, side: 4.2}

// 위에서 아래로 갈수록 map이 작아진다. across는 한 줄에 놓는 map의 수이다.
const STAGES: Array<{name: Exclude<StageName, "out">; plane: Plane; maps: number; size: number; across: number}> = [
    {name: "enc1", plane: {x: -6.4, y: 3, side: 3.8, height: 1.9}, maps: 8, size: 64, across: 4},
    {name: "enc2", plane: {x: -4.6, y: 0.3, side: 2.8}, maps: 16, size: 32, across: 4},
    {name: "enc3", plane: {x: -2.8, y: -2.6, side: 2.8, height: 1.4}, maps: 32, size: 16, across: 8},
    {name: "mid", plane: {x: 0, y: -4.9, side: 2.4, height: 1.8}, maps: 48, size: 8, across: 8},
    {name: "dec3", plane: {x: 2.8, y: -2.6, side: 2.8, height: 1.4}, maps: 32, size: 16, across: 8},
    {name: "dec2", plane: {x: 4.6, y: 0.3, side: 2.8}, maps: 16, size: 32, across: 4},
    {name: "dec1", plane: {x: 6.4, y: 3, side: 3.8, height: 1.9}, maps: 8, size: 64, across: 4},
]

const build = (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const place = (tile: Tile, plane: Plane, title: string) => {
        stand(tile.mesh, plane)
        scene.add(tile.mesh, titleAbove(plane, title, 0.46))
        return tile
    }
    const image = place(new Tile(SIZE, SIZE, IMAGE.side), IMAGE, "image")
    const output = place(new Tile(SIZE, SIZE, OUTPUT.side), OUTPUT, "output")
    const tiles = STAGES.map(({plane, maps, size, across}) =>
        place(new Tile(size * across, size * maps / across, plane.side, plane.height), plane, `${maps} × ${size}²`))
    const color = "#6366f1"
    addPipes(stage, [
        {path: [[-9.4, 3, 0], [-8.2, 3, 0]], color, stage: 0},
        {path: [[-6.7, 1.9, 0], [-6.7, 0.3, 0], [-6, 0.3, 0]], color, stage: 1},
        {path: [[-4.9, -1.2, 0], [-4.9, -2.6, 0], [-4.2, -2.6, 0]], color, stage: 2},
        {path: [[-3, -3.5, 0], [-3, -4.9, 0], [-1.3, -4.9, 0]], color, stage: 3},
        {path: [[1.1, -4.9, 0], [3, -4.9, 0], [3, -3.6, 0]], color, stage: 4},
        {path: [[4.1, -2.6, 0], [4.9, -2.6, 0], [4.9, -1.4, 0]], color, stage: 5},
        {path: [[5.9, 0.3, 0], [6.7, 0.3, 0], [6.7, 1.8, 0]], color, stage: 6},
        {path: [[8.1, 3, 0], [9.5, 3, 0]], color, stage: 7},
    ])
    // Encoder의 map을 decoder로 넘기는 연결
    const across = new THREE.Group()
    for (const [y, x] of [[3, 4.6], [0.3, 3.2], [-2.6, 1.4]]) {
        across.add(rod(new THREE.Vector3(-x, y, 0), new THREE.Vector3(x - 0.35, y, 0), 0.07, new THREE.MeshLambertMaterial({color: "#10b981"})))
        const tip = new THREE.Mesh(new THREE.ConeGeometry(0.2, 0.4, 16), new THREE.MeshLambertMaterial({color: "#10b981"}))
        tip.rotation.z = -Math.PI / 2
        tip.position.set(x - 0.2, y, 0)
        across.add(tip)
    }
    const marks = segments([], "#f59e0b")
    marks.frustumCulled = false
    scene.add(across, marks)
    return {
        paint: ({image: pixels, trace, output: result, skip, picked: {row, col}}: SegmentationPicture) => {
            paintImage(image, pixels)
            paintImage(output, result)
            STAGES.forEach(({name, across: n}, i) => tiles[i].paint(montage(trace[name], n), heat))
            across.visible = skip
            redrawSegments(marks, [IMAGE, OUTPUT].flatMap((p) => frame(p, (col - 1) / SIZE, (row - 1) / SIZE, (col + 2) / SIZE, (row + 2) / SIZE)))
            redraw()
        },
        listen: (use: (at: {row: number; col: number}) => void) => onPick(() => [image.mesh, output.mesh], ({uv}) => {
            if (uv) use(image.cell(uv))
        }),
    }
}

const SegmentationView = ({picture, onPick}: {picture: SegmentationPicture; onPick: (at: {row: number; col: number}) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-3.5, 1.5, 27], target: [0.2, -0.6, 0]}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Activations of every stage of the U-Net in 3D", "U-Net의 모든 단계의 activation을 나타낸 3D 그림")}/>
}

export default SegmentationView
