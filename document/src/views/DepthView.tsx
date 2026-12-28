import {useEffect} from "react"
import * as THREE from "three"
import {Matrix} from "../engine/mlp"
import {useTr} from "../i18n"
import {empty, frame, redrawSegments, segments, stand} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {label, signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

const SIDE = 2.7
const SPAN = 15                     // 첫 layer와 마지막 layer 사이의 거리
const ROWS = [1.75, -1.75]          // 위는 z, 아래는 gradient

export interface DepthPicture {
    z: Matrix[]                     // hidden layer마다 하나. 행은 example, 열은 unit
    delta: Matrix[]
    picked: number                  // 선택한 layer. 0에서 센다
}

const rms = ({data}: Matrix) => Math.sqrt(data.reduce((sum, v) => sum + v * v, 0) / data.length)

const build = ({scene, redraw, onPick}: Stage) => {
    const planes = new THREE.Group()
    const border = segments([], "#f59e0b")
    border.frustumCulled = false
    scene.add(planes, border)
    let tiles: Tile[][] = []
    const at = (i: number, n: number) => (n > 1 ? i / (n - 1) - 0.5 : 0) * SPAN
    return {
        paint: ({z, delta, picked}: DepthPicture) => {
            const n = z.length
            if (tiles[0]?.length !== n || tiles[0][0].rows !== z[0].cols || tiles[0][0].cols !== z[0].rows) {
                empty(planes)
                tiles = ROWS.map((y) => z.map((m, i) => {
                    const tile = new Tile(m.rows, m.cols, SIDE)
                    stand(tile.mesh, {x: at(i, n), y, side: SIDE})
                    planes.add(tile.mesh)
                    return tile
                }))
                for (const [row, name] of [[0, "z"], [1, "dL/dz"]] as const) {
                    const title = label(name, 0.7)
                    title.position.set(-SPAN / 2 - 2.6, ROWS[row], 0)
                    planes.add(title)
                }
                for (const i of [0, n - 1]) {
                    const title = label(`layer ${i + 1}`, 0.6)
                    title.position.set(at(i, n), ROWS[0] + SIDE / 2 + 0.6, 0)
                    planes.add(title)
                }
            }
            // z는 첫 layer, gradient는 마지막 hidden layer를 기준으로 색을 정한다. 신호가 출발하는 쪽이다.
            for (const [row, layers, reference] of [[0, z, z[0]], [1, delta, delta[n - 1]]] as const) {
                const unit = 2.5 * rms(reference) || 1
                layers.forEach((m, i) => {
                    // Tile은 unit을 행, example을 열로 놓는다.
                    const turned = Float64Array.from({length: m.data.length}, (_, k) => m.data[(k % m.rows) * m.cols + Math.floor(k / m.rows)])
                    tiles[row][i].paint(turned, (v) => signed(Number.isFinite(v) ? v / unit : 1))
                })
            }
            redrawSegments(border, ROWS.flatMap((y) => frame({x: at(picked, n), y, side: SIDE + 0.1}, 0, 0, 1, 1)))
            redraw()
        },
        listen: (use: (layer: number) => void) => onPick(() => tiles.flat().map((x) => x.mesh), ({object}) => {
            const i = tiles.flat().findIndex((x) => x.mesh === object)
            use(i % tiles[0].length)
        }),
    }
}

const DepthView = ({picture, onPick}: {picture: DepthPicture; onPick: (layer: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [1.5, 1.5, 19], target: [-0.8, 0.1, 0]}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Weighted sums and gradients of all hidden layers in 3D", "모든 hidden layer의 가중합과 gradient를 나타낸 3D 그림")}/>
}

export default DepthView
