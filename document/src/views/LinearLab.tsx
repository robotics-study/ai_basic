import {useCallback, useMemo, useState} from "react"
import {accuracy, descend, smoothness, Step} from "../engine/linear"
import {Kind, Points, sample} from "../engine/points"
import {useTr} from "../i18n"
import {M} from "../ui/math"
import {useFrames} from "../ui/useFrames"
import LinearView from "./LinearView"
import {scientificTex} from "../ui/numbers"

const COUNT = 60
const LIMIT = 1000
const RANGE: Partial<Record<Kind, number>> = {separable: 10}
const DECAYS = [0, 0.01, 0.1, 1]
const FAR = 1e3                     // weight의 norm이 이보다 크면 발산으로 본다
const START = [-0.8, 0.6]           // 처음 weight. 그림의 범위에 대한 비율

const LinearLab = () => {
    const t = useTr()
    const [kind, setKind] = useState<Kind>("overlapping")
    const [points, setPoints] = useState<Points>(() => sample("overlapping", COUNT, 1))
    const [decay, setDecay] = useState(0)
    const [power, setPower] = useState(0)       // rate * bound = 2^power
    const range = RANGE[kind] ?? 5
    const bound = useMemo(() => smoothness(points.x, decay), [points, decay])
    const rate = 2 ** power / bound
    const from = useCallback((a: number, b: number, set = points, l2 = decay, r = range): Step[] =>
        descend(set.x, set.y, [a * r, b * r], 0, 0, l2), [points, decay, range])
    const [path, setPath] = useState<Step[]>(() => from(START[0], START[1]))
    const [running, setRunning] = useState(false)

    const now = path[path.length - 1]
    const norm = Math.hypot(...now.w)
    const slope = Math.hypot(...now.grad)
    const diverged = norm > FAR
    const finished = path.length > LIMIT || slope < 1e-6 || diverged
    const step = () => setPath((old) => [...old, ...descend(points.x, points.y, old[old.length - 1].w, rate, 1, decay).slice(1)])
    useFrames(running && !finished, step)

    const choose = (next: Kind) => {
        const set = sample(next, COUNT, 1)
        setKind(next)
        setPoints(set)
        setPath(from(START[0], START[1], set, decay, RANGE[next] ?? 5))
        setRunning(false)
    }
    // 데이터나 목적함수가 바뀌면 지금 weight에서 경로를 새로 시작한다.
    const restart = (set: Points, l2: number, w: Float64Array) => {
        const safe = Math.hypot(...w) > FAR ? [START[0] * range, START[1] * range] : w
        setPath(descend(set.x, set.y, safe, 0, 0, l2))
    }
    const flip = useCallback((row: number) => {
        const y = {...points.y, data: points.y.data.map((v, i) => (i === row ? 1 - v : v))}
        setPoints({...points, y})
        setPath((old) => descend(points.x, y, old[old.length - 1].w, 0, 0, decay))
    }, [points, decay])
    const start = useCallback((a: number, b: number) => setPath(from(a, b)), [from])
    const picture = useMemo(() => ({points, decay, range, path}), [points, decay, range, path])
    const f = (v: number) => (Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? scientificTex(v) : v.toFixed(3))
    const names: Array<[Kind, string]> = [
        ["overlapping", t("overlapping classes", "겹치는 두 class")], ["separable", t("linearly separable", "linearly separable")], ["xor", "XOR"],
    ]
    return (
        <section className="lab">
            <div className="row">
                {names.map(([k, name]) => <button key={k} className={k === kind ? "chip on" : "chip"} onClick={() => choose(k)}>{name}</button>)}
            </div>
            <LinearView picture={picture} onFlip={flip} onStart={start}/>
            <div className="row">
                <button className="primary" disabled={finished} onClick={() => setRunning(!running)}>{running && !finished ? t("Pause", "일시정지") : t("Train", "학습")}</button>
                <button className="chip" disabled={finished} onClick={step}>{t("One step", "한 step")}</button>
                <button className="chip" onClick={() => {
                    setRunning(false)
                    setPath(from(START[0], START[1]))
                }}>{t("Reset", "초기화")}</button>
                <label>
                    <M x="\eta\Lambda"/> = {(2 ** power).toFixed(2)}{" "}
                    <input type="range" min={-4} max={5} step={0.5} value={power} aria-label={t("learning rate times the curvature bound", "learning rate와 곡률 상한의 곱")}
                           onChange={(e) => setPower(Number(e.target.value))}/>
                </label>
                <span><M x="\lambda"/></span>
                {DECAYS.map((v) => <button key={v} className={v === decay ? "chip on" : "chip"} onClick={() => {
                    setDecay(v)
                    restart(points, v, now.w)
                }}>{v}</button>)}
            </div>
            <div className="formula" aria-live="off">
                <M x={`t = ${path.length - 1}, \\quad w = (${f(now.w[0])},\\; ${f(now.w[1])}), \\quad \\eta = ${f(rate)}`}/>
                <M x={`J(w) = ${f(now.loss)}, \\quad \\lVert \\nabla J(w) \\rVert = ${f(slope)}, \\quad \\text{accuracy} = ${(100 * accuracy(points.x, points.y, now.w)).toFixed(1)}\\%`}/>
                {diverged && <small>{t("The iteration diverges. The learning rate is too large.", "반복이 발산한다. Learning rate가 너무 크다.")}</small>}
            </div>
            <p className="hint">{t(
                "Figure 1. Logistic regression with two weights on 60 points. Left: the points at height 0 or 1 according to their label, the predicted probability as a surface, the residuals p − y as orange segments and the decision boundary in yellow. Right: the objective over the two weights and the path of gradient descent. Selecting a point changes its label. Selecting a position on the right surface sets the initial weights.",
                "그림 1. 점 60개에 대한, weight가 두 개인 logistic regression. 왼쪽은 label에 따라 높이 0 또는 1에 놓은 점, 곡면으로 나타낸 예측 확률, 주황색 선분으로 나타낸 잔차 p − y, 노란색 decision boundary이다. 오른쪽은 두 weight에 대한 목적함수와 gradient descent의 경로이다. 점을 선택하면 label이 바뀌고, 오른쪽 곡면의 위치를 선택하면 weight의 초깃값이 바뀐다.")}</p>
        </section>
    )
}

export default LinearLab
