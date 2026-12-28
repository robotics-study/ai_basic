import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {empty, onPlane, Plane, segments, stand, titleAbove} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {label, signed, Tile} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

export interface Grid {
    rows: number
    cols: number
    data: ArrayLike<number>
}

export interface LoraPicture {
    base: Grid
    a: Grid
    b: Grid
    update: Grid                // 배율을 곱한 s B A
    singular: number[]
    name: string
}

const UNIT = 4.6 / 160          // 행렬의 한 칸
const THICK = 0.16              // rank 방향의 칸은 보이도록 두껍게 그린다

// 제곱평균제곱근의 2.5배를 가장 진한 색으로 칠한다.
const level = (data: ArrayLike<number>): number => {
    let sum = 0
    for (let i = 0; i < data.length; i++) sum += data[i] ** 2
    return 2.5 * Math.sqrt(sum / data.length) || 1
}

const build = ({scene, redraw}: Stage) => {
    const body = new THREE.Group()
    scene.add(body)
    return {
        paint: ({base, a, b, update, singular, name}: LoraPicture) => {
            empty(body)
            const put = (grid: Grid, plane: Plane, title: string, scale = level(grid.data)) => {
                const tile = new Tile(grid.cols, grid.rows, plane.side, plane.height ?? plane.side)
                stand(tile.mesh, plane)
                tile.paint(grid.data, (v) => signed(v / scale))
                body.add(tile.mesh, titleAbove(plane, title, 0.5))
            }
            const high = base.rows * UNIT
            const sign = (text: string, x: number) => {
                const tag = label(text, 0.8)
                tag.position.set(x, 0, 0)
                body.add(tag)
            }
            put(base, {x: -8.2, y: 0, side: base.cols * UNIT, height: high}, name)
            const thin = {x: -4.4, y: 0, side: b.cols * THICK, height: high}
            const wide = {x: -1.6, y: 0, side: a.cols * UNIT, height: a.rows * THICK}
            put(b, thin, "s B")
            put(a, wide, "A")
            sign("=", 0.9)
            // 원래 행렬과 같은 색 눈금을 쓰면 update의 상대적인 크기가 보인다.
            put(update, {x: 3.4, y: 0, side: update.cols * UNIT, height: high}, "s B A", level(base.data))
            // s B와 A의 안쪽 차원이 같음을 나타내는 선
            body.add(segments([onPlane(thin, 1, 0.5), onPlane(wide, 0, 0.5)], "#94a3b8", 0.6))
            const most = Math.max(...singular, 1e-9)
            const title = label("singular values", 0.5)
            title.position.set(8.2, high / 2 + 0.36, 0)
            body.add(title)
            singular.forEach((s, i) => {
                const long = 0.04 + 2.4 * s / most
                const bar = new THREE.Mesh(new THREE.BoxGeometry(long, 0.3, 0.3), new THREE.MeshLambertMaterial({color: "#22d3ee"}))
                const y = high / 2 - 0.4 - i * 0.5
                bar.position.set(7.2 + long / 2, y, 0)
                const tag = label(s.toFixed(2), 0.36)
                tag.position.set(7.05 - tag.scale.x / 2, y, 0)
                body.add(bar, tag)
            })
            redraw()
        },
    }
}

const LoraView = ({picture}: {picture: LoraPicture}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [0, 1.5, 21], target: [0.3, 0.1, 0]}, build)
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("The frozen matrix, the two trained factors, their product and its singular values", "고정된 행렬, 학습한 두 인자, 두 인자의 곱과 그 singular value")}/>
}

export default LoraView
