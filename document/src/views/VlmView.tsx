import {useEffect} from "react"
import * as THREE from "three"
import {SIZE} from "../engine/scenes"
import {useTr} from "../i18n"
import {addBars, addPipes, empty, frame, onPlane, Pipe, Plane, Prediction, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

// 그림 → CLIP image encoder(고정) → projector → decoder. 판의 한 행은 sequence의 위치 하나이다.

const SHOWN = 32
export const PATCHES = 16

export interface VlmData {
    image: Float64Array
    features: Float64Array[]        // image encoder의 patch 행 16개
    tokens: Float64Array[]          // projector를 지난 image token 16개
    names: string[]                 // image token 뒤의 단어들
    stream: Float64Array[]          // 선택한 block 뒤의 decoder stream
    weights: Float64Array[]         // 선택한 head의 [reader][source]
    reader: number
    predictions: Prediction[]
}

const IMAGE: Plane = {x: -13, y: 0, side: 4.6}
const FEATURES: Plane = {x: -7.6, y: 0, side: 2.4, height: 4.6}
const TOKENS: Plane = {x: -3.6, y: 0, side: 2.4, height: 4.6}
const SEQUENCE: Plane = {x: 1.2, y: 0, side: 3, height: 10}
const MAP: Plane = {x: 6.8, y: 0, side: 5}
const MAIN = "#6366f1"
const MIX = "#c9a227"

const normalise = (rows: Float64Array[]) => {
    const flat = new Float64Array(rows.length * SHOWN)
    rows.forEach((r, i) => flat.set(r.subarray(0, SHOWN), i * SHOWN))
    const s = Math.sqrt(flat.reduce((a, v) => a + v * v, 0) / Math.max(flat.length, 1))
    return flat.map((v) => v / (2 * s || 1))
}

const builder = (encoder: string) => (stage: Stage) => {
    const {scene, redraw} = stage
    const place = (tile: Tile, plane: Plane, title: string, parent: THREE.Object3D = scene) => {
        stand(tile.mesh, plane)
        parent.add(tile.mesh, titleAbove(plane, title, 0.5))
        return tile
    }
    const picture = place(new Tile(SIZE, SIZE, IMAGE.side), IMAGE, "image")
    const overlay = new Tile(4, 4, IMAGE.side)
    overlay.mesh.material.transparent = true
    overlay.mesh.material.opacity = 0.36
    stand(overlay.mesh, IMAGE)
    overlay.mesh.translateZ(0.04)
    scene.add(overlay.mesh)
    const features = place(new Tile(SHOWN, PATCHES, FEATURES.side, FEATURES.height), FEATURES, encoder)
    const tokens = place(new Tile(SHOWN, PATCHES, TOKENS.side, TOKENS.height), TOKENS, "projector")
    addPipes(stage, [
        {path: [[-10.7, 0, 0], [-8.8, 0, 0]], color: MAIN, stage: 0},
        {path: [[-6.4, 0, 0], [-4.8, 0, 0]], color: MAIN, stage: 1},
        {path: [[-2.4, 0, 0], [-1.2, 0, 0], [-1.2, 2.7, 0], [-0.3, 2.7, 0]], color: MAIN, stage: 2},
        {path: [[2.7, 0, 0], [4.3, 0, 0]], color: MIX, stage: 3},
    ] as Pipe[])
    // sequence 길이가 바뀌면 판을 새로 만든다.
    const varying = new THREE.Group()
    const marks = new THREE.Group()
    const bars = new THREE.Group()
    scene.add(varying, marks, bars)
    const paintBars = addBars(bars, 11.6, 3)
    let rows = 0
    let sequence: Tile | null = null
    let map: Tile | null = null
    return {
        paint: (d: VlmData) => {
            const n = d.stream.length
            if (n !== rows) {
                empty(varying)
                rows = n
                sequence = place(new Tile(SHOWN, n, SEQUENCE.side, SEQUENCE.height), SEQUENCE, "decoder stream", varying)
                map = place(new Tile(n, n, MAP.side), MAP, "attention weights", varying)
                d.names.forEach((w, i) => {
                    const name = label(w, 0.26, w === "?" ? "#eab308" : "#8b9bb4")
                    name.position.copy(onPlane(SEQUENCE, 0, (PATCHES + i + 0.5) / n)).add(new THREE.Vector3(-0.25 - name.scale.x / 2, 0, 0))
                    varying.add(name)
                })
                const brace = label("image tokens", 0.3, "#8b9bb4")
                brace.position.copy(onPlane(SEQUENCE, 0, PATCHES / n / 2)).add(new THREE.Vector3(-0.3 - brace.scale.x / 2, 0, 0))
                varying.add(brace, segments(frame(SEQUENCE, 0, 0, 1, PATCHES / n), "#94a3b8"))
            }
            picture.paint(Array.from({length: SIZE * SIZE}, (_, i) => i), (i) =>
                [0, 1, 2].map((c) => 255 * d.image[c * SIZE * SIZE + i]) as [number, number, number])
            const looks = d.weights[d.reader].subarray(0, PATCHES)
            const top = Math.max(...looks, 1e-9)
            overlay.paint(looks.map((v) => v / top), heat)
            features.paint(normalise(d.features), signed)
            tokens.paint(normalise(d.tokens), signed)
            sequence?.paint(normalise(d.stream), signed)
            const flat = new Float64Array(n * n)
            d.weights.forEach((r, i) => flat.set(r, i * n))
            map?.paint(flat.map((v) => Math.sqrt(v)), heat)
            empty(marks)
            marks.add(segments(frame(SEQUENCE, 0, d.reader / n, 1, (d.reader + 1) / n), "#facc15"),
                segments(frame(MAP, 0, d.reader / n, 1, (d.reader + 1) / n), "#f43f5e"),
                segments(frame(MAP, 0, 0, PATCHES / n, 1), "#94a3b8"))
            paintBars(d.predictions)
            redraw()
        },
    }
}

const VlmView = ({data, encoder = "CLIP patches (frozen)"}: {data: VlmData; encoder?: string}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-4, 3.5, 38], target: [-0.5, -0.5, 0], fov: 30}, builder(encoder))
    useEffect(() => void handle?.paint(data), [handle, data])
    return <StageBox box={box} error={error} move={move} label={t("Vision-language model in 3D", "vision-language model을 나타낸 3D 그림")}/>
}

export default VlmView
