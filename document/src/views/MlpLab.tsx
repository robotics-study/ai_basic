import {useMemo, useState} from "react"
import {advance, Fit, patterns, problem, start} from "../engine/approximation"
import {Activation, spec} from "../engine/mlp"
import {Kind} from "../engine/points"
import {useTr} from "../i18n"
import {M} from "../ui/math"
import {useFrames} from "../ui/useFrames"
import MlpView, {GRID, UnitId} from "./MlpView"

const LIMIT = 2000
const PER_FRAME = 8
const RATE = 1
const SETS: Array<[Kind, string]> = [["xor", "XOR"], ["rings", "rings"]]

const MlpLab = () => {
    const t = useTr()
    const [kind, setKind] = useState<Kind>("xor")
    const [width, setWidth] = useState(4)
    const [layers, setLayers] = useState(1)
    const [activation, setActivation] = useState<Activation>("relu")
    const [seed, setSeed] = useState(1)
    const net = useMemo(() => spec([2, ...Array<number>(layers).fill(width), 1], {activation}), [layers, width, activation])
    const points = useMemo(() => problem(kind), [kind])
    const fresh = useMemo(() => start(net, points, seed), [net, points, seed])
    // 설정이 바뀌면 이전 설정의 결과를 쓰지 않는다.
    const [state, setState] = useState<{from: Fit; fit: Fit}>({from: fresh, fit: fresh})
    const fit = state.from === fresh ? state.fit : fresh
    const [running, setRunning] = useState(false)
    const [picked, setPicked] = useState<UnitId>({layer: 1, unit: 0})
    const unit = picked.layer <= layers && picked.unit < width ? picked : {layer: 1, unit: 0}
    const finished = fit.step >= LIMIT
    const run = (steps: number) => setState({from: fresh, fit: advance(net, points, fit, RATE, Math.min(steps, LIMIT - fit.step))})
    useFrames(running && !finished, () => run(PER_FRAME))

    const picture = useMemo(() => ({spec: net, params: fit.params, points}), [net, fit, points])
    const regions = useMemo(() => patterns(net, fit.params, GRID), [net, fit])
    const choose = (use: () => void) => () => {
        setRunning(false)
        use()
    }
    const chip = (key: string, on: boolean, use: () => void) => <button key={key} className={on ? "chip on" : "chip"} onClick={choose(use)}>{key}</button>

    const w = fit.params[`W${unit.layer}`]
    const row = Array.from(w.data.subarray(unit.unit * w.cols, (unit.unit + 1) * w.cols))
    const f = (v: number) => (v < 0 ? "-" : "+") + Math.abs(v).toFixed(2)
    const source = (j: number) => (unit.layer === 1 ? `x_{${j + 1}}` : `a^{(1)}_{${j + 1}}`)
    const sum = `z^{(${unit.layer})}_{${unit.unit + 1}} = ${row.map((v, j) => `${f(v)}\\,${source(j)}`).join(" ")} ${f(fit.params[`b${unit.layer}`].data[unit.unit])}`
    return (
        <section className="lab">
            <div className="row">
                {SETS.map(([k, name]) => <button key={k} className={k === kind ? "chip on" : "chip"} onClick={choose(() => setKind(k))}>{name}</button>)}
                <span>{t("hidden layers", "hidden layer의 수")}</span>{[1, 2].map((n) => chip(String(n), n === layers, () => setLayers(n)))}
                <span>{t("width", "width")}</span>{[2, 3, 4, 8].map((n) => chip(String(n), n === width, () => setWidth(n)))}
                {(["relu", "tanh"] as const).map((a) => chip(a === "relu" ? "ReLU" : "tanh", a === activation, () => setActivation(a)))}
            </div>
            <MlpView picture={picture} unit={unit} onPick={setPicked}/>
            <div className="row">
                <button className="primary" disabled={finished} onClick={() => setRunning(!running)}>{running && !finished ? t("Pause", "일시정지") : t("Train", "학습")}</button>
                <button className="chip" disabled={finished} onClick={() => run(1)}>{t("One step", "한 step")}</button>
                <button className="chip" onClick={choose(() => setState({from: fresh, fit: fresh}))}>{t("Reset", "초기화")}</button>
                <button className="chip" onClick={choose(() => setSeed(seed % 100 + 1))}>{t(`Next initial weights (seed ${seed})`, `다음 초깃값 (seed ${seed})`)}</button>
            </div>
            <div className="formula" aria-live="off">
                <M x={`t = ${fit.step}, \\quad J = ${fit.loss.toFixed(4)}, \\quad \\text{accuracy} = ${(100 * fit.accuracy).toFixed(1)}\\%`}/>
                {activation === "relu" && <span>{t(`activation patterns on the displayed square: ${regions}`, `그림의 정사각형 안에 있는 activation pattern의 수: ${regions}`)}</span>}
                <M x={sum}/>
            </div>
            <p className="hint">{t(
                "Figure 1. A multilayer perceptron during training. Each plane shows the activation of one unit as a function of the input, with x1 to the right and x2 upwards. Cyan is positive and red is negative. The lines are weights, with the same colors. The surface on the right is the output z, the gray plane is z = 0 and the yellow curve is the decision boundary. The thin curves on the surface are the sets on which the weighted sum of a hidden unit is 0. Selecting a hidden unit marks its curve in pink and displays its weighted sum.",
                "그림 1. 학습 중인 multilayer perceptron. 판 하나는 unit 하나의 activation을 입력의 함수로 나타낸 것이며, 오른쪽이 x1, 위쪽이 x2이다. 하늘색은 양수, 빨간색은 음수이다. 선은 weight이고 색의 뜻은 같다. 오른쪽 곡면은 출력 z, 회색 평면은 z = 0, 노란 곡선은 decision boundary이다. 곡면 위의 가는 선은 각 hidden unit의 가중합이 0인 집합이다. Hidden unit을 선택하면 그 선이 분홍색으로 표시되고 가중합의 식이 나타난다.")}</p>
        </section>
    )
}

export default MlpLab
