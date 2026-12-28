import {useCallback, useEffect, useMemo, useState} from "react"
import {answer, carryChain, complete, Completion, DIGITS, encode, Format, prompt, solution, vote} from "../engine/reasoning"
import {Rng} from "../engine/rng"
import {run} from "../engine/transformer"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import Range from "../ui/Range"
import {useWeights} from "../ui/useWeights"
import ReasoningView, {ReasoningPicture} from "./ReasoningView"

const TOP = 10 ** DIGITS - 1
const PROBLEMS: Array<[number, number]> = [[48215, 17390], [12345, 23412], [99999, 1], [45678, 54322], [73846, 26155]]
const ANSWERS = 7                   // 그림에 적는 답의 수

const Loaded = ({models}: {models: Record<Format, Weights>}) => {
    const t = useTr()
    const [[a, b], setProblem] = useState(PROBLEMS[0])
    const [format, setFormat] = useState<Format>("direct")
    const [temperature, setTemperature] = useState(1)
    const [count, setCount] = useState(9)
    const [seed, setSeed] = useState(1)
    const [done, setDone] = useState<Completion[]>([])
    const [picked, setPicked] = useState(0)
    const w = models[format]

    // Sample 하나를 쓰는 데 수십 ms가 걸리므로 하나씩 나누어 계산한다.
    useEffect(() => {
        const text = prompt(a, b)
        const rng = new Rng(seed)
        const out: Completion[] = []
        setDone([])
        setPicked(0)
        const known = run(w, encode(text))
        let timer = 0
        let shown = -Infinity
        const advance = () => {
            const stop = performance.now() + 20
            while (out.length < count && performance.now() < stop) out.push(complete(w, text, format, temperature, rng, known))
            // 장면을 다시 그리는 비용이 sample 몇 개의 계산과 비슷하므로 드물게 갱신한다.
            if (out.length === count || performance.now() - shown > 250) {
                setDone([...out])
                shown = performance.now()
            }
            if (out.length < count) timer = window.setTimeout(advance, 0)
        }
        timer = window.setTimeout(advance, 60)
        return () => clearTimeout(timer)
    }, [w, a, b, format, temperature, count, seed])

    const truth = solution(a, b, format)
    const answers = useMemo(() => done.map((c) => answer(c.text)), [done])
    const winner = vote(answers)
    const correct = answers.filter((v) => v === a + b).length
    const row = Math.min(picked, Math.max(done.length - 1, 0))
    const picture = useMemo((): ReasoningPicture => {
        const counts = new Map<string, number>()
        for (const v of answers) {
            const name = v === null ? "–" : String(v)
            counts.set(name, (counts.get(name) ?? 0) + 1)
        }
        return {
            picked: row, paths: done.map((c) => ({...c, right: [...c.text].map((x, i) => x === truth[i])})),
            tally: [...counts].sort((x, y) => y[1] - x[1]).slice(0, ANSWERS).map(([name, n]) => ({name, count: n, right: name === String(a + b)})),
        }
    }, [done, answers, row, truth, a, b])
    const choose = useCallback((i: number) => setPicked(i), [])
    const number = (value: number, name: string, use: (v: number) => void) => (
        <input className="command" style={{width: 110}} type="number" min={0} max={TOP} value={value} aria-label={name}
               onChange={(e) => use(Math.min(Math.max(Math.round(Number(e.target.value)) || 0, 0), TOP))}/>
    )
    return (
        <>
            <div className="row">
                {number(a, t("first number", "첫째 수"), (v) => setProblem([v, b]))} + {number(b, t("second number", "둘째 수"), (v) => setProblem([a, v]))}
                {PROBLEMS.map(([x, y]) => <button key={x} className={x === a && y === b ? "chip on" : "chip"} onClick={() => setProblem([x, y])}>{x} + {y}</button>)}
            </div>
            <div className="row">
                <button className={format === "direct" ? "chip on" : "chip"} onClick={() => setFormat("direct")}>{t("answer only", "답만 출력")}</button>
                <button className={format === "scratchpad" ? "chip on" : "chip"} onClick={() => setFormat("scratchpad")}>scratchpad</button>
                <Range name="temperature" value={temperature} range={[0, 2, 0.1]} onChange={setTemperature}>temperature {temperature.toFixed(1)}</Range>
                <Range name={t("number of samples", "sample의 수")} value={count} range={[1, 33, 2]} onChange={setCount}>N = {count}</Range>
                <button className="chip" onClick={() => setSeed(seed + 1)}>{t("Sample again", "다시 sampling")}</button>
            </div>
            <ReasoningView picture={picture} onChoose={choose}/>
            <div className="formula" aria-live="polite">
                <span>{t(`${a} + ${b} = ${a + b}, longest carry chain ${carryChain(a, b)}`, `${a} + ${b} = ${a + b}, 가장 긴 carry chain ${carryChain(a, b)}`)}</span>
                <span>{t(`Correct samples: ${correct} of ${done.length}. Majority vote: ${winner ?? "–"} (${winner === a + b ? "correct" : "wrong"}). `, `정답인 sample: ${done.length}개 중 ${correct}개. Majority vote: ${winner ?? "–"}(${winner === a + b ? "정답" : "오답"}). `)}
                    {t(`A verifier that recognizes the correct answer ${correct ? "finds" : "does not find"} it.`, `정답을 판별하는 verifier를 쓰면 정답을 ${correct ? "찾는다" : "찾지 못한다"}.`)}</span>
                {done[row] && <code style={{overflowWrap: "anywhere"}}>{prompt(a, b)}{[...done[row].text].map((c, i) =>
                    <span key={i} style={c === truth[i] ? undefined : {color: "#f43f5e", fontWeight: 700}}>{c}</span>)}</code>}
            </div>
            <p className="hint">{t(
                "Figure 1. N solutions of one addition, sampled from the chosen model. Each row is a sample and each column a character. The height is the probability that the model gave to the character it wrote, and red marks characters that differ from the correct solution. The selected sample is written in front of the scene and below it. The bars on the right count the votes for each answer. At temperature 0 all samples are equal.",
                "그림 1. 선택한 모델이 sampling한, 덧셈 하나에 대한 풀이 N개. 행은 sample, 열은 글자이다. 높이는 모델이 자신이 쓴 글자에 부여한 확률이고, 붉은색은 올바른 풀이와 다른 글자이다. 선택한 sample은 그림의 앞쪽과 아래에 적혀 있다. 오른쪽 막대는 답마다 얻은 표의 수이다. Temperature가 0이면 모든 sample이 같다.")}</p>
        </>
    )
}

const ReasoningLab = () => {
    const t = useTr()
    const [direct, scratchpad] = [useWeights("addition_direct"), useWeights("addition_scratchpad")]
    const models = useMemo(() => (direct.weights && scratchpad.weights ? {direct: direct.weights, scratchpad: scratchpad.weights} : null), [direct.weights, scratchpad.weights])
    return (
        <section className="lab">
            {models ? <Loaded models={models}/> : <p className="notice">{direct.error ?? scratchpad.error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default ReasoningLab
