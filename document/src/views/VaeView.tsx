import {useEffect} from "react"
import * as THREE from "three"
import {matrix, Matrix} from "../engine/mlp"
import {useTr} from "../i18n"
import {addPipes, onPlane, Plane, redrawSegments, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {Surface} from "../ui/surface"
import {heat, label, signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export const REACH = 4              // latent 좌표의 범위는 -4..4
const CELLS = 40
const SIZE = 9
const TALL = 2.2
const HIDDEN = 8                    // hidden layer의 unit 64개를 8 × 8로 놓는다

// class 열 개의 색. 이웃한 숫자가 서로 다른 색상이 되도록 한다.
export const CLASS_COLORS = ["#e11d48", "#0ea5e9", "#f59e0b", "#10b981", "#8b5cf6", "#f472b6", "#84cc16", "#f97316", "#14b8a6", "#6366f1"]

export const LATENT_GRID: Matrix = matrix((CELLS + 1) ** 2, 2, Array.from({length: (CELLS + 1) ** 2}, (_, i) =>
    [(2 * (i % (CELLS + 1)) / CELLS - 1) * REACH, (2 * Math.floor(i / (CELLS + 1)) / CELLS - 1) * REACH]).flat())

export interface LatentMap {
    points: ArrayLike<number>       // 시험 이미지의 q의 평균
    labels: number[]
    density: Float64Array           // LATENT_GRID에서의 aggregate posterior
}

export interface VaePicture {
    map: LatentMap
    input: ArrayLike<number>
    encoderUnits: ArrayLike<number>
    mean: ArrayLike<number>
    std: ArrayLike<number>
    z: [number, number]
    decoderUnits: ArrayLike<number>
    output: ArrayLike<number>       // pixel이 1일 확률
    pixel: number
    pull: number[]                  // 선택한 pixel의 logit에 대한 decoder unit의 기여
}

const INPUT: Plane = {x: -13, y: 1.6, side: 4}
const ENCODER: Plane = {x: -8.4, y: 1.6, side: 2.2}
const DECODER: Plane = {x: 8.4, y: 1.6, side: 2.2}
const OUTPUT: Plane = {x: 13, y: 1.6, side: 4}

const build = (stage: Stage) => {
    const {scene, redraw, onPick} = stage
    const plate = (p: Plane, cells: number, title: string) => {
        const tile = new Tile(cells, cells, p.side)
        stand(tile.mesh, p)
        scene.add(tile.mesh, titleAbove(p, title))
        return tile
    }
    const [input, encoder, decoder, output] = [plate(INPUT, 28, "x"), plate(ENCODER, HIDDEN, "encoder"), plate(DECODER, HIDDEN, "decoder"), plate(OUTPUT, 28, "p(x|z)")]
    const blue = "#38bdf8"
    addPipes(stage, [
        {path: [[-11.4, 1.6, 0], [-9.4, 1.6, 0]], color: blue, stage: 0},
        {path: [[-7.4, 1.4, 0], [-4.8, -0.9, 0]], color: blue, stage: 1},
        {path: [[4.8, -0.9, 0], [7.4, 1.4, 0]], color: blue, stage: 2},
        {path: [[9.4, 1.6, 0], [11.4, 1.6, 0]], color: blue, stage: 3},
    ])
    const ground = new Surface(CELLS, SIZE)
    ground.mesh.position.y = -1.6
    scene.add(ground.mesh)
    for (const [text, x, z] of [["z1", 0, SIZE / 2 + 0.7], ["z2", SIZE / 2 + 0.6, 0]] as const) {
        const sprite = label(text, 0.62)
        sprite.position.set(x, -1.6, z)
        scene.add(sprite)
    }
    const points = new THREE.InstancedMesh(new THREE.SphereGeometry(0.065, 8, 6), new THREE.MeshLambertMaterial(), 1000)
    points.frustumCulled = false
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.2, 20, 14), new THREE.MeshLambertMaterial({color: "#ff5c8a"}))
    const [ellipse, marks, ties] = [segments([], "#ffffff"), segments([], "#f59e0b"), segments([], "#f59e0b", 0.55)]
    for (const o of [ellipse, marks, ties]) o.frustumCulled = false
    scene.add(points, ball, ellipse, marks, ties)
    let shown: LatentMap | null = null
    return {
        paint: ({map, input: x, encoderUnits, mean, std, z, decoderUnits, output: p, pixel, pull}: VaePicture) => {
            if (shown !== map) {
                shown = map
                const top = map.density.reduce((a, b) => Math.max(a, b), 1e-12)
                // 제곱근을 높이로 쓰면 가장자리의 낮은 density도 보인다.
                const height = (i: number) => Math.sqrt(map.density[i] / top)
                ground.paint((i) => TALL * height(i), (i) => heat(0.05 + 0.6 * height(i)))
                points.count = Math.min(map.labels.length, 1000)
                for (let i = 0; i < points.count; i++) {
                    points.setMatrixAt(i, new THREE.Matrix4().makeTranslation(ground.on(map.points[2 * i] / REACH, map.points[2 * i + 1] / REACH, 0.05)))
                    points.setColorAt(i, new THREE.Color(CLASS_COLORS[map.labels[i]]))
                }
                points.instanceMatrix.needsUpdate = true
                if (points.instanceColor) points.instanceColor.needsUpdate = true
            }
            input.paint(x, heat)
            encoder.paint(encoderUnits, signed)
            decoder.paint(decoderUnits, signed)
            output.paint(p, heat)
            ball.position.copy(ground.on(z[0] / REACH, z[1] / REACH, 0.12))
            // q의 표준편차 1배와 2배인 타원.
            redrawSegments(ellipse, [1, 2].flatMap((k) => Array.from({length: 48}, (_, i) => [i, i + 1].map((j) => {
                const angle = j / 48 * 2 * Math.PI
                return ground.on((mean[0] + k * std[0] * Math.cos(angle)) / REACH, (mean[1] + k * std[1] * Math.sin(angle)) / REACH, 0.1)
            })).flat()))
            const [r, c] = [Math.floor(pixel / 28), pixel % 28]
            const corners = [[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]].map(([a, b]) => onPlane(OUTPUT, a / 28, b / 28, 0.05))
            redrawSegments(marks, corners.flatMap((q, i) => [q, corners[(i + 1) % 4]]))
            const reach = Math.max(...pull.map(Math.abs), 1e-9)
            // 기여가 작은 unit까지 이으면 선이 판을 가린다.
            redrawSegments(ties, pull.flatMap((v, i) => (Math.abs(v) > 0.4 * reach
                ? [onPlane(DECODER, (i % HIDDEN + 0.5) / HIDDEN, (Math.floor(i / HIDDEN) + 0.5) / HIDDEN), onPlane(OUTPUT, (c + 0.5) / 28, (r + 0.5) / 28, 0.05)] : [])))
            redraw()
        },
        listen: (onLatent: (z: [number, number]) => void, onPixel: (pixel: number) => void) =>
            onPick(() => [ground.mesh, output.mesh], ({object, point, uv}) => {
                if (object === ground.mesh) {
                    const clamp = (v: number) => Math.min(Math.max(v / (SIZE / 2) * REACH, -REACH), REACH)
                    onLatent([clamp(point.x), clamp(-point.z)])
                } else if (uv) {
                    const {row, col} = output.cell(uv)
                    onPixel(row * 28 + col)
                }
            }),
    }
}

interface VaeViewProps {
    picture: VaePicture
    onLatent: (z: [number, number]) => void
    onPixel: (pixel: number) => void
}

const VaeView = ({picture, onLatent, onPixel}: VaeViewProps) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-2.7, 13.3, 27.7], target: [0, -0.2, 0]}, build)
    useEffect(() => handle?.listen(onLatent, onPixel), [handle, onLatent, onPixel])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Encoder, two-dimensional latent space and decoder in 3D", "Encoder, 2차원 latent space, decoder를 나타낸 3D 그림")}/>
}

export default VaeView
