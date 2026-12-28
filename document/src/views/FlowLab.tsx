import {useMemo, useState} from "react"
import {keep} from "../engine/diffusion"
import {curved, integrate, learned, linear, paramsOf, straightness, Velocity} from "../engine/flow"
import {matrix, Matrix} from "../engine/mlp"
import {density, Kind} from "../engine/planar"
import {Rng} from "../engine/rng"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import {M} from "../ui/math"
import Range from "../ui/Range"
import {useFrames} from "../ui/useFrames"
import {useWeights} from "../ui/useWeights"
import KindChips from "./KindChips"
import {GRID} from "./ParticlesLab"
import PathView, {stateAt} from "./PathView"

const COUNT = 80
const TICKS = 200
const FINE = 1000                   // 기준이 되는 경로의 Euler step 수
const STEPS = [1, 2, 4, 8, 16, 32, 64]
const COLORS = ["#f59e0b", "#0ea5c6", "#8b5cf6"]

const distance = (a: Matrix, b: Matrix): number => Math.sqrt(a.data.reduce((sum, v, i) => sum + (v - b.data[i]) ** 2, 0) / a.rows)

const f = (v: number) => v.toFixed(2)

const Loaded = ({weights}: {weights: Weights}) => {
    const t = useTr()
    const [kind, setKind] = useState<Kind>("sides")
    const [power, setPower] = useState(3)
    const [seed, setSeed] = useState(1)
    const [tick, setTick] = useState(TICKS)
    const [running, setRunning] = useState(false)
    const [chosen, setChosen] = useState(0)
    const steps = STEPS[power]
    const names = useMemo(() => [t("diffusion path", "diffusion 경로"), t("straight path", "직선 경로"), t("rectified", "rectified")], [t])
    const fields: Velocity[] = useMemo(() => [curved(kind), linear(kind), learned(paramsOf(weights, `${kind}.`))], [weights, kind])
    const start = useMemo(() => matrix(COUNT, 2, new Rng(seed).normals(2 * COUNT)), [seed])
    const reference = useMemo(() => integrate(linear(kind), start, FINE)[FINE], [kind, start])
    const paths = useMemo(() => fields.map((u) => integrate(u, start, steps)), [fields, start, steps])
    // 오차 곡선은 step 수마다 다시 적분하므로 화면 하나에 하나씩 계산한다.
    // 어떤 field와 noise에 대한 값인지 함께 두어, 설정이 바뀌면 이전 값을 쓰지 않는다.
    const [curve, setCurve] = useState({fields, start, errors: [] as number[][]})
    const errors = curve.fields === fields && curve.start === start ? curve.errors : []
    useFrames(errors.length < STEPS.length, () => {
        const n = STEPS[errors.length]
        setCurve({fields, start, errors: [...errors, fields.map((u) => distance(integrate(u, start, n)[n], reference))]})
    })
    useFrames(running && tick < TICKS, () => setTick(Math.min(tick + 1, TICKS)))
    const now = tick / TICKS
    const state = stateAt(paths[0], now)
    const time = state / steps
    const picture = useMemo(() => {
        const kept = keep(1 - time)
        const plates = [density(kind, GRID, Math.sqrt(kept), Math.sqrt(1 - kept)), density(kind, GRID, time, 1 - time), null]
        return {kind, now, chosen, panels: paths.map((path, i) => ({name: names[i], color: COLORS[i], path, density: plates[i]}))}
    }, [kind, paths, now, time, chosen, names])
    const lines = names.map((name, i) => ({name, color: COLORS[i], values: errors.map((e) => e[i])}))
    const pair = (v: ArrayLike<number>) => `(${f(v[0])},\\, ${f(v[1])})`
    const at = paths[1][state].data.slice(2 * chosen, 2 * chosen + 2)
    const u = state < steps ? fields[1](matrix(1, 2, at), time).data : null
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
                <Range name={t("number of Euler steps", "Euler step 수")} value={power} range={[0, STEPS.length - 1, 1]} onChange={setPower}>{t("Euler steps", "Euler step 수")} {steps}</Range>
                <button className="chip" onClick={() => setSeed(seed % 100 + 1)}>{t(`Next noise (seed ${seed})`, `다음 noise (seed ${seed})`)}</button>
            </div>
            <div className="formula" aria-live="off">
                <M x={u
                    ? `\\boldsymbol{x}_t = ${pair(at)}, \\quad \\boldsymbol{u}(\\boldsymbol{x}_t, t) = ${pair(u)}, \\quad \\boldsymbol{x}_t + \\tfrac{1}{${steps}} \\boldsymbol{u} = ${pair(at.map((v, i) => v + u[i] / steps))}`
                    : `\\boldsymbol{x}_1 = ${pair(at)}`}/>
            </div>
            <p className="hint" aria-live="polite">{t("Straightness of the displayed trajectories", "표시한 경로의 straightness")}: {names.map((name, i) => `${name} ${straightness(paths[i]).toFixed(3)}`).join(", ")}</p>
            <Chart x={STEPS} lines={lines} logX logY range={[1e-3, 10]} cursor={steps} xLabel={t("number of Euler steps", "Euler step 수")} yLabel={t("error of the end points", "끝점의 오차")}/>
            <p className="hint">{t(
                `Figure 1. Trajectories of ${COUNT} points from the same noise (left) to grasp positions (right) under three velocity fields. The first two are exact, and the plate shows their marginal density. The third is a network trained on the pairs of end points of the second. The chart gives the root mean square distance of the end points from those of the straight path with ${FINE} steps. The formula gives the next Euler step of the red point in the middle panel, and selecting a point changes it.`,
                `그림 1. 점 ${COUNT}개가 같은 noise(왼쪽)에서 세 velocity field를 따라 grasp 위치(오른쪽)로 이동하는 경로. 앞의 두 field는 정확한 값이고 판은 그 주변 density이다. 셋째는 둘째 field의 양 끝점 쌍으로 학습한 신경망이다. 그래프는 직선 경로를 ${FINE} step으로 적분한 끝점과의 평균제곱근 거리이다. 수식은 가운데 그림의 빨간 점에 대한 다음 Euler step이며, 점을 선택하면 바뀐다.`)}</p>
        </>
    )
}

const FlowLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("flow_rectified")
    return (
        <section className="lab">
            {weights ? <Loaded weights={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default FlowLab
