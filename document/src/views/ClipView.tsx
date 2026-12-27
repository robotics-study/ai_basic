import {useEffect} from "react"
import * as THREE from "three"
import {SIZE} from "../engine/scenes"
import {useTr} from "../i18n"
import {addBars, addPipes, empty, frame, onPlane, Pipe, Plane, Prediction, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, label, signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

// 위 줄은 image encoder, 아래 줄은 text encoder. 두 embedding의 내적이 오른쪽 막대가 된다.

const SHOWN = 32
const TEXT_ROWS = 32

export interface ClipData {
    image: Float64Array
    vision: Float64Array[]          // ViT 마지막 block의 17행
    imageEmbedding: Float64Array
    words: string[]                 // 선택한 caption과 <end>
    text: Float64Array[]
    textEmbedding: Float64Array
    attention: Float64Array         // class token이 patch 16개를 읽는 weight, head 평균
    scores: Prediction[]
}

const IMAGE: Plane = {x: -12, y: 3, side: 4.4}
const VIT: Plane = {x: -5.6, y: 3, side: 3, height: 4.4}
const IMAGE_EMBED: Plane = {x: -0.6, y: 3, side: 0.5, height: 4.4}
const WORDS: Plane = {x: -5.6, y: -4, side: 3, height: 5}
const TEXT_EMBED: Plane = {x: -0.6, y: -4, side: 0.5, height: 5}
const MAIN = "#6366f1"
const MIX = "#c9a227"

const build = (stage: Stage) => {
    const {scene, redraw} = stage
    const place = (tile: Tile, plane: Plane, title: string, size = 0.5) => {
        stand(tile.mesh, plane)
        scene.add(tile.mesh, titleAbove(plane, title, size))
        return tile
    }
    const picture = place(new Tile(SIZE, SIZE, IMAGE.side), IMAGE, "image")
    // class token이 각 patch를 읽는 weight를 그림 위에 반투명하게 겹친다.
    const overlay = new Tile(4, 4, IMAGE.side)
    overlay.mesh.material.transparent = true
    overlay.mesh.material.opacity = 0.32
    stand(overlay.mesh, IMAGE)
    overlay.mesh.translateZ(0.04)
    scene.add(overlay.mesh)
    for (let i = 1; i < 4; i++) {
        scene.add(segments([onPlane(IMAGE, i / 4, 0, 0.06), onPlane(IMAGE, i / 4, 1, 0.06), onPlane(IMAGE, 0, i / 4, 0.06), onPlane(IMAGE, 1, i / 4, 0.06)], "#94a3b8"))
    }
    const vit = place(new Tile(SHOWN, 17, VIT.side, VIT.height), VIT, "ViT output")
    const imageEmbed = place(new Tile(1, 64, IMAGE_EMBED.side, IMAGE_EMBED.height), IMAGE_EMBED, "image embedding", 0.42)
    const words = place(new Tile(SHOWN, TEXT_ROWS, WORDS.side, WORDS.height), WORDS, "text encoder output")
    const textEmbed = place(new Tile(1, 64, TEXT_EMBED.side, TEXT_EMBED.height), TEXT_EMBED, "text embedding", 0.42)
    const pipes: Pipe[] = [
        {path: [[-9.7, 3, 0], [-7.4, 3, 0]], color: MAIN, stage: 0},
        {path: [[-3.9, 4.9, 0], [-1.8, 4.9, 0], [-1.8, 3, 0], [-0.9, 3, 0]], color: MAIN, stage: 1},
        {path: [[-3.9, -1.7, 0], [-1.8, -1.7, 0], [-1.8, -4, 0], [-0.9, -4, 0]], color: MAIN, stage: 1},
        {path: [[-0.2, 3, 0], [1.6, 3, 0], [1.6, 0.4, 0], [3, 0.4, 0]], color: MIX, stage: 2},
        {path: [[-0.2, -4, 0], [1.6, -4, 0], [1.6, -0.4, 0], [3, -0.4, 0]], color: MIX, stage: 2},
    ]
    addPipes(stage, pipes)
    const dot = label("cos · exp(s)", 0.48, MIX)
    dot.position.set(1.7, 0, 0)
    scene.add(dot)
    const names = new THREE.Group()
    const bars = new THREE.Group()
    scene.add(names, bars)
    const paintBars = addBars(bars, 6.2, 2.4, "similarity")
    const spread = (rows: Float64Array[], rowsShown: number) => {
        const flat = new Float64Array(rowsShown * SHOWN)
        rows.slice(0, rowsShown).forEach((r, i) => flat.set(r.subarray(0, SHOWN), i * SHOWN))
        const s = Math.sqrt(flat.reduce((a, v) => a + v * v, 0) / Math.max(rows.length * SHOWN, 1))
        return flat.map((v) => v / (2 * s || 1))
    }
    return {
        paint: (d: ClipData) => {
            picture.paint(Array.from({length: SIZE * SIZE}, (_, i) => i), (i) =>
                [0, 1, 2].map((c) => 255 * d.image[c * SIZE * SIZE + i]) as [number, number, number])
            const top = Math.max(...d.attention)
            overlay.paint(d.attention.map((v) => v / top), heat)
            vit.paint(spread(d.vision, 17), signed)
            words.paint(spread(d.text, TEXT_ROWS), signed)
            imageEmbed.paint(d.imageEmbedding.map((v) => v * 4), signed)
            textEmbed.paint(d.textEmbedding.map((v) => v * 4), signed)
            empty(names)
            d.words.forEach((w, i) => {
                const name = label(w, 0.22, w === "<end>" ? "#eab308" : "#8b9bb4")
                name.position.copy(onPlane(WORDS, 0, (i + 0.5) / TEXT_ROWS)).add(new THREE.Vector3(-0.25 - name.scale.x / 2, 0, 0))
                names.add(name)
            })
            names.add(segments(frame(WORDS, 0, (d.words.length - 1) / TEXT_ROWS, 1, d.words.length / TEXT_ROWS), "#eab308"),
                segments(frame(VIT, 0, 0, 1, 1 / 17), "#eab308"))
            paintBars(d.scores)
            redraw()
        },
    }
}

const ClipView = ({data}: {data: ClipData}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-4, 3, 34], target: [-1.5, -0.5, 0], fov: 30}, build)
    useEffect(() => void handle?.paint(data), [handle, data])
    return <StageBox box={box} error={error} move={move} label={t("CLIP in 3D", "CLIP을 나타낸 3D 그림")}/>
}

export default ClipView
