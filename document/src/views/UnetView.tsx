import {useEffect} from "react"
import {Maps} from "../engine/cnn"
import {Layer, UnetTrace} from "../engine/unet"
import {useTr} from "../i18n"
import {addPipes, onPlane, Plane, redrawSegments, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {heat, signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export interface UnetPicture {
    trace: UnetTrace
    noisy: Float64Array             // x_t
    noise: Float64Array             // guidance를 적용한 noise 예측
    clean: Float64Array             // x_0의 추정
    pixel: number
}

interface LayerPlate extends Plane {
    layer: Layer
    title: string
    maps: number
    size: number                    // map 한 변의 칸 수
    across: number                  // 한 줄에 놓는 map의 수
}

// 해상도가 같은 block을 같은 높이에 둔다.
const [TOP, MIDDLE, LOW] = [4.6, 0, -4.2]
const BLOCKS: LayerPlate[] = [
    {layer: "down1", title: "24 @ 28×28", x: -8.6, y: TOP, side: 4.2, height: 2.8, maps: 24, size: 28, across: 6},
    {layer: "down2", title: "48 @ 14×14", x: -5.4, y: MIDDLE, side: 3.6, height: 2.7, maps: 48, size: 14, across: 8},
    {layer: "down3", title: "64 @ 7×7", x: -2, y: LOW, side: 2.6, maps: 64, size: 7, across: 8},
    {layer: "mid", title: "64 @ 7×7", x: 2, y: LOW, side: 2.6, maps: 64, size: 7, across: 8},
    {layer: "up2", title: "48 @ 14×14", x: 5.4, y: MIDDLE, side: 3.6, height: 2.7, maps: 48, size: 14, across: 8},
    {layer: "up1", title: "24 @ 28×28", x: 8.6, y: TOP, side: 4.2, height: 2.8, maps: 24, size: 28, across: 6},
]
type ImageName = "noisy" | "noise" | "clean"
const IMAGES: Array<Plane & {name: ImageName; title: string}> = [
    {name: "noisy", title: "xₜ", x: -14, y: TOP, side: 3.6},
    {name: "noise", title: "noise", x: 14, y: TOP, side: 3.6},
    {name: "clean", title: "x₀ estimate", x: 14, y: -1.6, side: 3.6},
]

// 여러 map을 판 하나에 이어 붙인다.
const montage = ({across, size, maps}: LayerPlate, {data}: Maps): Float64Array => {
    const width = across * size
    const out = new Float64Array(maps * size * size)
    for (let m = 0, i = 0; m < maps; m++) for (let r = 0; r < size; r++) {
        const row = (Math.floor(m / across) * size + r) * width + m % across * size
        for (let c = 0; c < size; c++, i++) out[row + c] = data[i]
    }
    return out
}

const build = (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const blocks = BLOCKS.map((b) => {
        const tile = new Tile(b.across * b.size, b.maps / b.across * b.size, b.side, b.height)
        stand(tile.mesh, b)
        scene.add(tile.mesh, titleAbove(b, b.title, 0.62))
        return tile
    })
    const images = IMAGES.map((p) => {
        const tile = new Tile(28, 28, p.side)
        stand(tile.mesh, p)
        scene.add(tile.mesh, titleAbove(p, p.title, 0.62))
        return tile
    })
    const [blue, violet] = ["#38bdf8", "#8b5cf6"]
    addPipes(stage, [
        {path: [[-12.4, TOP, 0], [-10.5, TOP, 0]], color: blue, stage: 0},
        {path: [[-8.6, TOP - 1.7, 0], [-8.6, MIDDLE, 0], [-7.1, MIDDLE, 0]], color: blue, stage: 1},
        {path: [[-6.7, TOP, 0], [6.7, TOP, 0]], color: violet, stage: 1},
        {path: [[-5.4, MIDDLE - 1.6, 0], [-5.4, LOW, 0], [-3.4, LOW, 0]], color: blue, stage: 2},
        {path: [[-3.7, MIDDLE, 0], [3.7, MIDDLE, 0]], color: violet, stage: 2},
        {path: [[-0.7, LOW, 0], [0.7, LOW, 0]], color: blue, stage: 3},
        {path: [[3.3, LOW, 0], [5.4, LOW, 0], [5.4, MIDDLE - 1.5, 0]], color: blue, stage: 4},
        {path: [[7.1, MIDDLE, 0], [8.6, MIDDLE, 0], [8.6, TOP - 1.6, 0]], color: blue, stage: 5},
        {path: [[10.5, TOP, 0], [12.4, TOP, 0]], color: blue, stage: 6},
        {path: [[14, TOP - 1.95, 0], [14, 1.25, 0]], color: blue, stage: 7},
    ])
    const marks = segments([], "#f59e0b")
    marks.frustumCulled = false
    scene.add(marks)
    return {
        paint: ({trace, noisy, noise, clean, pixel}: UnetPicture) => {
            BLOCKS.forEach((b, i) => {
                const values = montage(b, trace[b.layer])
                const top = values.reduce((a, v) => Math.max(a, Math.abs(v)), 1e-6)
                // 큰 값 몇 개가 나머지를 모두 어둡게 만들지 않게 한다.
                blocks[i].paint(values, (v) => signed(2.5 * v / top))
            })
            images[0].paint(noisy, (v) => heat((v / 1.5 + 1) / 2))
            images[1].paint(noise, (v) => signed(v / 2.5))
            images[2].paint(clean, (v) => heat((v + 1) / 2))
            const [r, c] = [Math.floor(pixel / 28), pixel % 28]
            // 같은 위치의 pixel 세 개가 sampling의 식 하나에 함께 들어간다.
            redrawSegments(marks, IMAGES.flatMap((p) => {
                const corners = [[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]].map(([a, b]) => onPlane(p, a / 28, b / 28, 0.05))
                return corners.flatMap((q, i) => [q, corners[(i + 1) % 4]])
            }))
            redraw()
        },
        listen: (use: (pixel: number) => void) => onPick(() => images.map((i) => i.mesh), ({object, uv}) => {
            const tile = images.find((i) => i.mesh === object)
            if (!tile || !uv) return
            const {row, col} = tile.cell(uv)
            use(row * 28 + col)
        }),
    }
}

const UnetView = ({picture, onPick}: {picture: UnetPicture; onPick: (pixel: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-3, 5, 40], target: [0, 0.8, 0]}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Activations of the U-Net at one sampling step in 3D", "Sampling step 하나에서 U-Net의 activation을 나타낸 3D 그림")}/>
}

export default UnetView
