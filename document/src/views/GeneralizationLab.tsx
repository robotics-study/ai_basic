import {useMemo, useRef, useState} from "react"
import {examples, LARGEST, SCALE, torque} from "../engine/arm"
import {biasVariance, meanSquare, predict, problem, Problem, ridge, solve, stopped} from "../engine/generalization"
import {matrix} from "../engine/mlp"
import {Rng} from "../engine/rng"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import {M} from "../ui/math"
import Range from "../ui/Range"
import {useFrames} from "../ui/useFrames"
import ArmView, {GRID, Pose} from "./ArmView"

const COUNT = 30
const DRAWS = 12
const WIDTHS = [4, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 28, 30, 32, 34, 37, 40, 45, 50, 60, 80, 120, 200, 400]
const TEST = examples(200, new Rng(99))
const BUDGET = 12                   // 한 화면에서 계산에 쓰는 시간(ms)

type Penalty = "none" | "ridge" | "steps"

const kept = (kind: Penalty, power: number, s: Float64Array): Float64Array =>
    (kind === "steps" ? stopped(s, 10 ** power) : ridge(s, kind === "ridge" ? 10 ** power : 0))

// Singular direction마다 정규화 계수만 곱하면 예측이 나오도록 미리 계산한 값. 정규화를 바꿀 때 분해를 다시 하지 않는다.
interface Fit {
    q: Problem
    parts: Float64Array[]           // 방향마다 테스트 입력에서의 예측
}

const prepare = (q: Problem): Fit => ({
    q, parts: Array.from(q.d.s, (_, k) => predict(q.units, solve(q.d, q.y, q.d.s.map((_, i) => Number(i === k))), TEST.x)),
})

const combine = ({parts}: Fit, share: Float64Array): Float64Array => {
    const out = new Float64Array(TEST.x.rows)
    parts.forEach((p, k) => p.forEach((v, i) => {
        out[i] += share[k] * v
    }))
    return out
}

// 학습 example에 대한 잔차. 특이벡터가 나타내지 못하는 부분은 어떤 해에서도 남는다.
const trainingError = ({q: {d: {u}, y}}: Fit, share: Float64Array): number => {
    const left = y.slice()
    for (let k = 0; k < u.rows; k++) {
        const row = u.data.subarray(k * u.cols, (k + 1) * u.cols)
        const c = row.reduce((sum, v, i) => sum + v * y[i], 0) * share[k]
        row.forEach((v, i) => {
            left[i] -= v * c
        })
    }
    return left.reduce((sum, v) => sum + v * v, 0) / left.length
}

const median = (values: number[]): number => {
    const sorted = [...values].sort((a, b) => a - b)
    const half = sorted.length >> 1
    return sorted.length % 2 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2
}

const POWERS: Record<"ridge" | "steps", number[]> = {
    ridge: Array.from({length: 25}, (_, i) => -6 + i / 3), steps: Array.from({length: 25}, (_, i) => i / 4),
}

const GeneralizationLab = () => {
    const t = useTr()
    const [index, setIndex] = useState(5)
    const [noise, setNoise] = useState(0.1)
    const [kind, setKind] = useState<Penalty>("none")
    const [powers, setPowers] = useState({ridge: -2, steps: 3})
    const [seed, setSeed] = useState(0)
    const [pose, setPose] = useState<Pose>([0.6, 0.9])
    const width = WIDTHS[index]
    const power = kind === "none" ? 0 : powers[kind]

    // 표본 추출을 반복한 결과. noise가 바뀌면 처음부터 다시 계산한다.
    const table = useRef<{noise: number; fits: Fit[][]}>({noise, fits: WIDTHS.map(() => [])})
    const [done, setDone] = useState(0)
    if (table.current.noise !== noise) table.current = {noise, fits: WIDTHS.map(() => [])}
    const total = WIDTHS.length * DRAWS
    useFrames(done < total, () => {
        const end = performance.now() + BUDGET
        let n = table.current.fits.reduce((sum, row) => sum + row.length, 0)
        for (; n < total && performance.now() < end; n++) {
            // 폭마다 한 번씩 돌아가며 채워 그래프 전체가 함께 정밀해지게 한다.
            const row = n % WIDTHS.length
            table.current.fits[row].push(prepare(problem(Math.floor(n / WIDTHS.length), COUNT, WIDTHS[row], noise)))
        }
        setDone(n)
    })

    const now = useMemo(() => {
        const q = problem(seed, COUNT, width, noise)
        return {q, points: examples(COUNT, new Rng(seed), noise)}
    }, [seed, width, noise])
    const w = useMemo(() => solve(now.q.d, now.q.y, kept(kind, power, now.q.d.s)), [now, kind, power])
    const picture = useMemo(() => ({fitted: predict(now.q.units, w, GRID), pose, points: now.points}), [now, w, pose])
    const errors = useMemo(() => [
        meanSquare(predict(now.q.units, w, now.q.x), now.q.y), meanSquare(predict(now.q.units, w, TEST.x), TEST.y.data)], [now, w])
    const share = kept(kind, power, now.q.d.s)
    const curve = useMemo(() => {
        const rows = table.current.fits.map((fits) => fits.map((fit) => {
            const k = kept(kind, power, fit.q.d.s)
            return [trainingError(fit, k), meanSquare(combine(fit, k), TEST.y.data)]
        }))
        return [0, 1].map((i) => rows.map((row) => (row.length ? median(row.map((e) => e[i])) : NaN)))
    }, [done, kind, power, noise])
    const axis: "ridge" | "steps" = kind === "steps" ? "steps" : "ridge"
    const split = useMemo(() => {
        const fits = table.current.fits[index]
        const pairs = POWERS[axis].map((p) => (fits.length > 1
            ? biasVariance(fits.map((fit) => combine(fit, kept(axis, p, fit.q.d.s))), TEST.y.data) : [NaN, NaN]))
        return [pairs.map((p) => p[0]), pairs.map((p) => p[1]), pairs.map((p) => p[0] + p[1])]
    }, [done, axis, index, noise])

    const e = (v: number) => (v < 1e-12 ? "0" : v < 1e-3 || v >= 1e3 ? v.toExponential(1).replace(/e([+-])(\d+)/, (_, s: string, n: string) => `\\cdot 10^{${s === "-" ? "-" : ""}${n}}`) : v.toFixed(4))
    const [q1, q2] = pose
    const guess = predict(now.q.units, w, matrix(1, 2, [q1 * SCALE, q2 * SCALE]))[0] * LARGEST
    return (
        <section className="lab">
            <ArmView picture={picture} onPose={setPose}/>
            <div className="row">
                <Range name={t("number of random features", "random feature의 수")} value={index} range={[0, WIDTHS.length - 1, 1]} onChange={setIndex}><M x={`p = ${width}`}/></Range>
                <span><M x="\sigma"/></span>
                {[0, 0.1, 0.2, 0.4].map((v) => <button key={v} className={v === noise ? "chip on" : "chip"} onClick={() => {
                    setNoise(v)
                    setDone(0)
                }}>{v}</button>)}
                <button className="chip" onClick={() => setSeed((seed + 1) % 100)}>{t(`Next training set (seed ${seed})`, `다음 학습 set (seed ${seed})`)}</button>
            </div>
            <div className="row">
                {([["none", t("minimum norm", "minimum norm")], ["ridge", "ridge"], ["steps", "early stopping"]] as const).map(([k, name]) => (
                    <button key={k} className={k === kind ? "chip on" : "chip"} onClick={() => setKind(k)}>{name}</button>
                ))}
                {kind === "ridge" && <Range name={t("ridge penalty", "ridge penalty")} value={powers.ridge} range={[-6, 2, 0.25]} onChange={(v) => setPowers({...powers, ridge: v})}><M x={`\\lambda = 10^{${powers.ridge}}`}/></Range>}
                {kind === "steps" && <Range name={t("gradient steps", "gradient step 수")} value={powers.steps} range={[0, 6, 0.25]} onChange={(v) => setPowers({...powers, steps: v})}><M x={`t = ${Math.round(10 ** powers.steps)}`}/></Range>}
            </div>
            <div className="formula" aria-live="off">
                <M x={`n = ${COUNT}, \\quad p = ${width}, \\quad \\lVert w \\rVert = ${e(Math.hypot(...w))}, \\quad \\textstyle\\sum_i f_i = ${share.reduce((a, b) => a + b, 0).toFixed(1)}`}/>
                <M x={`\\text{training error} = ${e(errors[0])}, \\quad \\text{test error} = ${e(errors[1])}`}/>
                <M x={`\\tau = ${torque(q1, q2).toFixed(2)}\\,\\text{N m}, \\quad \\hat\\tau = ${guess.toFixed(2)}\\,\\text{N m}`}/>
            </div>
            <Chart x={WIDTHS} logX logY range={[1e-4, 1e2]} cursor={width} xLabel={t("number of features p", "feature의 수 p")}
                   yLabel={t(`median error of ${DRAWS} training sets`, `학습 set ${DRAWS}개의 median 오차`)} lines={[
                {name: t("training", "학습"), color: "#f59e0b", values: curve[0]}, {name: "test", color: "#6366f1", values: curve[1]}]}/>
            <Chart x={POWERS[axis].map((p) => 10 ** p)} logX logY range={[1e-4, 1e2]} cursor={kind === "none" ? undefined : 10 ** power}
                   xLabel={axis === "steps" ? t(`gradient steps, p = ${width}`, `gradient step 수, p = ${width}`) : t(`ridge penalty λ, p = ${width}`, `ridge penalty λ, p = ${width}`)} yLabel={t("mean over the test poses", "테스트 자세에 대한 평균")} lines={[
                {name: "bias²", color: "#0ea5c6", values: split[0]}, {name: "variance", color: "#f43f5e", values: split[1]},
                {name: t("sum", "합"), color: "#6366f1", values: split[2], dashed: true}]}/>
            <p className="hint">{t(
                `Figure 1. Regression of the shoulder torque of a two-link arm on p random ReLU features, from ${COUNT} noisy measurements (yellow). Middle: the exact torque. Right: the fitted function, cut at 1.5 times the largest torque. The first chart shows the training and test error against p, the second one the decomposition of the test error at the selected p. Both use ${DRAWS} training sets with separate features, and are computed on the page while it is open. Errors are squared and relative to the largest torque. Selecting a position on a surface changes the pose of the arm.`,
                `그림 1. Noise가 있는 측정값 ${COUNT}개(노란색)에서 random ReLU feature p개로 2-link arm의 어깨 torque를 추정하는 regression. 가운데는 정확한 torque, 오른쪽은 추정한 함수이며 가장 큰 torque의 1.5배에서 자른다. 첫 그래프는 p에 따른 학습 오차와 테스트 오차, 둘째 그래프는 선택한 p에서 테스트 오차를 분해한 결과이다. 두 그래프 모두 feature를 따로 추출한 학습 set ${DRAWS}개를 사용하며, 페이지가 열려 있는 동안 계산한다. 오차는 가장 큰 torque를 1로 둔 값의 제곱이다. 곡면의 위치를 선택하면 arm의 자세가 바뀐다.`)}</p>
        </section>
    )
}

export default GeneralizationLab
