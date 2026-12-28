import {useMemo, useState} from "react"
import {clean, keep, rate, sample, times} from "../engine/diffusion"
import {matrix, Matrix} from "../engine/mlp"
import {density, Kind, MIXTURES, noise} from "../engine/planar"
import {Rng} from "../engine/rng"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import {M} from "../ui/math"
import Range from "../ui/Range"
import {useFrames} from "../ui/useFrames"
import KindChips from "./KindChips"
import PathView, {PLATE, REACH, stateAt} from "./PathView"

const COUNT = 300
const BINS = 26
const TICKS = 200
export const GRID = matrix(PLATE.length, 2, PLATE.flat())
const COLORS = {exact: "#94a3b8", ode: "#0ea5c6", sde: "#f59e0b"}

const scales = (t: number): [number, number] => [Math.sqrt(keep(t)), Math.sqrt(1 - keep(t))]

// 첫째 좌표의 히스토그램. 넓이가 1이 되도록 나눈다.
const histogram = ({rows, data}: Matrix): number[] => {
    const width = 2 * REACH / BINS
    const out = Array<number>(BINS).fill(0)
    for (let i = 0; i < rows; i++) {
        const b = Math.floor((data[2 * i] + REACH) / width)
        if (b >= 0 && b < BINS) out[b] += 1 / (rows * width)
    }
    return out
}

const CENTERS = Array.from({length: BINS}, (_, i) => ((i + 0.5) / BINS * 2 - 1) * REACH)

const exact = (kind: Kind, a: number, s: number): number[] => {
    const {weight, center, spread} = MIXTURES[kind]
    const variance = (a * spread) ** 2 + s * s
    // 히스토그램과 비교하려고 막대 하나의 폭에 대해 평균한다.
    const part = 8
    return CENTERS.map((x) => Array.from({length: part}, (_, j) => x + ((j + 0.5) / part - 0.5) * 2 * REACH / BINS)
        .reduce((sum, v) => sum + center.reduce((p, [c], k) => p + weight[k] * Math.exp(-((v - a * c) ** 2) / (2 * variance)), 0), 0)
        / part / Math.sqrt(2 * Math.PI * variance))
}

const f = (v: number) => v.toFixed(2)

const ParticlesLab = () => {
    const t = useTr()
    const [kind, setKind] = useState<Kind>("rim")
    const [steps, setSteps] = useState(100)
    const [eta, setEta] = useState(1)
    const [seed, setSeed] = useState(1)
    const [tick, setTick] = useState(140)
    const [running, setRunning] = useState(false)
    const [chosen, setChosen] = useState(0)
    const runs = useMemo(() => {
        const rng = new Rng(seed)
        const start = rng.normals(2 * COUNT)
        const predict = (x: Float64Array, at: number) => noise(kind, {rows: COUNT, cols: 2, data: x}, ...scales(at)).data
        return [0, eta].map((e) => sample(predict, start, steps, e, rng).map((data): Matrix => ({rows: COUNT, cols: 2, data})))
    }, [kind, steps, eta, seed])
    useFrames(running && tick < TICKS, () => setTick(Math.min(tick + 1, TICKS)))
    const now = tick / TICKS
    const state = stateAt(runs[0], now)
    const time = times(steps)[state]
    const picture = useMemo(() => {
        const [a, s] = scales(time)
        const plate = density(kind, GRID, a, s)
        return {
            kind, now, chosen,
            panels: [{name: "DDIM (η = 0)", color: COLORS.ode, path: runs[0], density: plate},
                {name: `η = ${eta}`, color: COLORS.sde, path: runs[1], density: plate}],
        }
    }, [kind, runs, now, time, chosen, eta])
    const lines = useMemo(() => [
        {name: t("exact marginal", "정확한 주변분포"), color: COLORS.exact, values: exact(kind, ...scales(time)), dashed: true},
        {name: "η = 0", color: COLORS.ode, values: histogram(runs[0][state])},
        {name: `η = ${eta} `, color: COLORS.sde, values: histogram(runs[1][state])},
    ], [kind, runs, state, time, eta, t])
    const at = runs[0][state].data.slice(2 * chosen, 2 * chosen + 2)
    const [a, s] = scales(time)
    // t = 0에서는 noise가 없어 score를 noise의 예측으로 나타낼 수 없다.
    const eps = time > 0 ? noise(kind, matrix(1, 2, at), a, s).data : null
    const pair = (v: ArrayLike<number>) => `(${f(v[0])},\\, ${f(v[1])})`
    return (
        <>
            <KindChips kind={kind} onKind={setKind}/>
            <PathView picture={picture} onPick={setChosen}/>
            <div className="row">
                <button className="primary" onClick={() => {
                    if (tick >= TICKS) setTick(0)
                    setRunning(tick >= TICKS || !running)
                }}>{running && tick < TICKS ? t("Pause", "일시정지") : t("Run", "실행")}</button>
                <Range name={t("time", "시각")} value={tick} range={[0, TICKS, 1]} onChange={(v) => {
                    setRunning(false)
                    setTick(v)
                }}><M x={`t = ${time.toFixed(2)}`}/></Range>
                <Range name={t("number of steps", "step 수")} value={steps} range={[5, 200, 5]} onChange={setSteps}>{t("steps", "step 수")} {steps}</Range>
                <Range name="eta" value={eta} range={[0.25, 1, 0.25]} onChange={setEta}><M x={`\\eta = ${eta}`}/></Range>
                <button className="chip" onClick={() => setSeed(seed % 100 + 1)}>{t(`Next noise (seed ${seed})`, `다음 noise (seed ${seed})`)}</button>
            </div>
            <div className="formula" aria-live="off">
                <M x={eps
                    ? `\\boldsymbol{x}_t = ${pair(at)}, \\quad \\boldsymbol{\\epsilon}^* = ${pair(eps)}, \\quad \\nabla \\log q_t = ${pair(eps.map((v) => -v / s))}, \\quad \\hat{\\boldsymbol{x}}_0 = ${pair(clean(at, eps, time))}, \\quad \\beta(t) = ${f(rate(time))}`
                    : `\\boldsymbol{x}_0 = ${pair(at)}`}/>
            </div>
            <Chart x={CENTERS} lines={lines} range={[0, Math.max(1.2, ...lines.flatMap((l) => l.values))]}
                   xLabel={t("first coordinate", "첫째 좌표")} yLabel={t("density", "density")}/>
            <p className="hint">{t(
                "Figure 1a. 300 points move from noise (left) to grasp positions (right). The gray shapes mark the objects at which the gripper closes. Both samplers start from the same noise and use the exact score of the mixture. The plate shows the exact marginal density at the displayed time, with the square root of the density as color. The chart compares the histograms of the first coordinate with the exact marginal. The formula gives the values for the red point of the left panel, and selecting a point changes it.",
                "그림 1a. 점 300개가 noise(왼쪽)에서 grasp 위치(오른쪽)로 이동한다. 회색 도형은 gripper가 잡는 물체이다. 두 sampler는 같은 noise에서 시작하고 mixture의 정확한 score를 쓴다. 판은 표시한 시각의 정확한 주변 density이고, density의 제곱근을 색으로 나타냈다. 그래프는 첫째 좌표의 히스토그램을 정확한 주변분포와 비교한다. 수식은 왼쪽 그림의 빨간 점에 대한 값이며, 점을 선택하면 바뀐다.")}</p>
        </>
    )
}

export default ParticlesLab
