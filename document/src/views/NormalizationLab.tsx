import {useMemo, useRef, useState} from "react"
import {examples} from "../engine/arm"
import {Activation, backward, forward, Matrix, matrix, Norm, spec, squaredLoss} from "../engine/mlp"
import {optimizer} from "../engine/optimization"
import {Rng} from "../engine/rng"
import {Run} from "../engine/training"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import {M} from "../ui/math"
import Range from "../ui/Range"
import {useFrames} from "../ui/useFrames"
import DepthView from "./DepthView"

const WIDTH = 32
const BATCH = 32
const TOTAL = 300
const SHOWN = 5                     // 그림을 다시 계산하는 step 간격
const SET = examples(256, new Rng(0))
const SEEN = {x: matrix(BATCH, 2, SET.x.data.slice(0, 2 * BATCH)), y: matrix(BATCH, 1, SET.y.data.slice(0, BATCH))}
const COLORS = ["#6366f1", "#f59e0b", "#0ea5c6", "#f43f5e"]

interface Setting {
    depth: number
    activation: Activation
    gain: number
    norm: Norm
    residual: boolean
    seed: number
}

const NORMS: Array<[Norm, string]> = [["none", "none"], ["batch", "batch norm"], ["layer", "layer norm"]]

const title = ({depth, activation, gain, norm, residual}: Setting): string =>
    [`L=${depth}`, activation === "relu" ? "ReLU" : "tanh", `gain ${gain}`, norm === "none" ? "" : norm === "batch" ? "BN" : "LN", residual ? "residual" : ""].filter(Boolean).join(", ")

const begin = ({depth, activation, gain, norm, residual, seed}: Setting): Run =>
    new Run(spec([2, ...Array<number>(depth - 1).fill(WIDTH), 1], {activation, gain, norm, residual}), optimizer("adam", 0.001), SET, BATCH, seed)

const rms = ({data}: Matrix, factor = 1) => factor * Math.sqrt(data.reduce((sum, v) => sum + v * v, 0) / data.length)
const f = (v: number) => (!Number.isFinite(v) ? "\\infty" : v !== 0 && (v < 0.01 || v >= 1000) ? v.toExponential(1).replace(/e([+-])(\d+)/, (_, s: string, n: string) => `\\cdot 10^{${s === "-" ? "-" : ""}${n}}`) : v.toFixed(2))

interface Curve {
    id: number
    name: string
    color: string
    values: number[]
}

const NormalizationLab = () => {
    const t = useTr()
    const [setting, setSetting] = useState<Setting>({depth: 40, activation: "relu", gain: 1, norm: "none", residual: false, seed: 1})
    const [picked, setPicked] = useState(0)
    const [running, setRunning] = useState(false)
    const [step, setStep] = useState(0)
    const [curves, setCurves] = useState<Curve[]>([])
    const count = useRef(0)
    // Run은 제자리에서 바뀌므로 step 수를 상태로 두어 다시 그린다.
    const run = useRef<Run>()
    run.current ??= begin(setting)
    const shown = Math.floor(step / SHOWN)

    const view = useMemo(() => {
        const {spec: s, params} = run.current ?? begin(setting)
        const trace = forward(s, params, SEEN.x)
        const {loss, grad} = squaredLoss(trace.z[trace.z.length - 1], SEEN.y)
        const {delta} = backward(s, params, trace, grad)
        return {z: trace.z.slice(1, -1), delta: delta.slice(1, -1), loss}
    }, [setting, shown])
    const layer = Math.min(picked, view.z.length - 1)
    const picture = useMemo(() => ({z: view.z, delta: view.delta, picked: layer}), [view, layer])
    const sizes = useMemo(() => ({z: view.z.map((m) => rms(m)), delta: view.delta.map((m) => rms(m, BATCH))}), [view])

    const change = (next: Partial<Setting>) => {
        const s = {...setting, ...next}
        run.current = begin(s)
        setSetting(s)
        setRunning(false)
        setStep(0)
    }
    const failed = !Number.isFinite(view.loss)
    const finished = step >= TOTAL || failed
    useFrames(running && !finished, () => {
        if (!run.current) return
        run.current.advance()
        setStep(step + 1)
        if ((step + 1) % SHOWN === 0) {
            const loss = run.current.loss()
            setCurves((old) => old.map((c, i) => (i === old.length - 1 ? {...c, values: [...c.values, loss]} : c)))
        }
    })
    const train = () => {
        if (step === 0 && !running && run.current) {
            const id = count.current++
            const curve = {id, name: `${id + 1}. ${title(setting)}`, color: COLORS[id % COLORS.length], values: [run.current.loss()]}
            // 앞선 세 번의 결과를 함께 두어 비교한다.
            setCurves((old) => [...old, curve].slice(-COLORS.length))
        }
        setRunning(!running)
    }
    const layers = view.z.map((_, i) => i + 1)
    return (
        <section className="lab">
            <div className="row">
                <span>{t("layers", "layer의 수")}</span>
                {[10, 20, 40].map((d) => <button key={d} className={d === setting.depth ? "chip on" : "chip"} onClick={() => change({depth: d})}>{d}</button>)}
                {(["relu", "tanh"] as const).map((a) => <button key={a} className={a === setting.activation ? "chip on" : "chip"} onClick={() => change({activation: a})}>{a === "relu" ? "ReLU" : "tanh"}</button>)}
                <Range name={t("initialization gain", "initialization의 gain")} value={setting.gain} range={[0.5, 4, 0.25]} onChange={(gain) => change({gain})}>
                    <M x={`\\operatorname{Var}(w) = ${setting.gain}/n`}/>
                </Range>
            </div>
            <div className="row">
                <span>{t("normalization", "normalization")}</span>
                {NORMS.map(([n, name]) => <button key={n} className={n === setting.norm ? "chip on" : "chip"} onClick={() => change({norm: n})}>{name}</button>)}
                <button className={setting.residual ? "chip on" : "chip"} aria-pressed={setting.residual} onClick={() => change({residual: !setting.residual})}>residual connection</button>
            </div>
            <DepthView picture={picture} onPick={setPicked}/>
            <div className="row">
                <button className="primary" disabled={finished} onClick={train}>{running && !finished ? t("Pause", "일시정지") : t("Train", "학습")}</button>
                <button className="chip" onClick={() => change({})}>{t("Reset", "초기화")}</button>
                <button className="chip" onClick={() => change({seed: setting.seed % 100 + 1})}>{t(`Next initial weights (seed ${setting.seed})`, `다음 초깃값 (seed ${setting.seed})`)}</button>
                <button className="chip" disabled={!curves.length || running} onClick={() => setCurves([])}>{t("Clear the curves", "곡선 지우기")}</button>
            </div>
            <div className="formula" aria-live="off">
                <M x={`t = ${step}, \\quad J = ${f(view.loss)}`}/>
                <M x={`l = ${layer + 1}: \\quad \\operatorname{rms}(z^{(l)}) = ${f(sizes.z[layer])}, \\quad \\operatorname{rms}(\\partial L / \\partial z^{(l)}) = ${f(sizes.delta[layer])}`}/>
                {failed && <small>{t("The values overflow, so training has stopped.", "값이 overflow하여 학습을 멈추었다.")}</small>}
            </div>
            <Chart x={layers} lines={[
                {name: "rms(z)", color: "#0ea5c6", values: sizes.z}, {name: "rms(∂L/∂z)", color: "#f43f5e", values: sizes.delta},
            ]} logY range={[1e-10, 1e10]} cursor={layer + 1} xLabel={t("hidden layer", "hidden layer")} yLabel={t("root mean square", "root mean square")}/>
            {curves.length > 0 && <Chart x={Array.from({length: TOTAL / SHOWN + 1}, (_, i) => i * SHOWN)} lines={curves} logY range={[1e-5, 10]} xLabel="step" yLabel={t("training loss", "학습 loss")}/>}
            <p className="hint">{t(
                "Figure 1. A network with hidden layers of 32 units, read from left to right. Every plane shows one layer, with units as rows and 32 examples as columns. Upper row: weighted sums z, on the color scale of the first layer. Lower row: derivatives of the loss, on the scale of the last hidden layer. Cyan is positive and red is negative, and a dark plane has values close to 0. Selecting a plane displays its size. The first chart shows both sizes for all layers. Training uses Adam with learning rate 0.001 and batches of 32 on the torque data of the previous page, and the second chart keeps the last four runs.",
                "그림 1. 32개의 unit으로 된 hidden layer를 왼쪽에서 오른쪽으로 놓은 신경망. 판 하나가 layer 하나이며, 행은 unit, 열은 example 32개이다. 위쪽은 가중합 z이고 색의 척도는 첫 layer에 맞추었다. 아래쪽은 loss의 미분이고 색의 척도는 마지막 hidden layer에 맞추었다. 하늘색은 양수, 빨간색은 음수이고, 어두운 판은 값이 0에 가깝다. 판을 선택하면 그 크기가 표시된다. 첫 그래프는 모든 layer에서 두 값의 크기이다. 학습은 이전 페이지의 torque 데이터에 Adam(learning rate 0.001, batch size 32)을 사용하며, 둘째 그래프에는 최근 네 번의 학습이 남는다.")}</p>
        </section>
    )
}

export default NormalizationLab
