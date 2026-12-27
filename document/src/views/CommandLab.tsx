import {useMemo, useState} from "react"
import {execute, isCommand, sample} from "../engine/commands"
import {decode, encode} from "../engine/seq2seq"
import {softmax, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {M} from "../ui/math"
import {css, heat} from "../ui/tiles"
import {useWeights} from "../ui/useWeights"
import CommandView, {AttentionStep} from "./CommandView"

const EXAMPLES = ["walk twice after left", "walk thrice then right then back twice", "left after walk twice after back"]
const LIMIT = 20        // 단어 수
const list = (x: unknown): string[] => (Array.isArray(x) ? x.map(String) : [])

const TURNS: Record<string, number> = {L: -1, R: 1}

// 동작열을 격자 위에서 실행한 경로.
const Route = ({actions, upTo}: {actions: string[]; upTo: number}) => {
    const t = useTr()
    let [x, y, heading] = [0, 0, 0]
    const poses = [[0, 0, 0]]
    for (const a of actions) {
        heading += TURNS[a] ?? 0
        const go = a === "F" ? 1 : a === "B" ? -1 : 0
        x += go * Math.round(Math.sin(heading * Math.PI / 2))
        y -= go * Math.round(Math.cos(heading * Math.PI / 2))
        poses.push([x, y, heading])
    }
    const [xs, ys] = [poses.map((p) => p[0]), poses.map((p) => p[1])]
    const [left, top] = [Math.min(...xs) - 1, Math.min(...ys) - 1]
    const [w, h] = [Math.max(...xs) - left + 1, Math.max(...ys) - top + 1]
    const at = poses[Math.min(upTo, poses.length - 1)]
    return (
        <svg className="route" viewBox={`${left} ${top} ${w} ${h}`} role="img" aria-label={t("Path of the robot", "로봇의 경로")}>
            {Array.from({length: w + 1}, (_, i) => <line key={`v${i}`} x1={left + i} x2={left + i} y1={top} y2={top + h} stroke="var(--border)" strokeWidth="0.02"/>)}
            {Array.from({length: h + 1}, (_, i) => <line key={`h${i}`} y1={top + i} y2={top + i} x1={left} x2={left + w} stroke="var(--border)" strokeWidth="0.02"/>)}
            <polyline points={poses.map((p) => `${p[0]},${p[1]}`).join(" ")} fill="none" stroke="#6366f1" strokeWidth="0.09" strokeLinejoin="round"/>
            <circle cx="0" cy="0" r="0.12" fill="#10b981"/>
            <path d="M0 -.34 .24 .24 0 .1 -.24 .24Z" fill="#f59e0b" transform={`translate(${at[0]} ${at[1]}) rotate(${at[2] * 90})`}/>
        </svg>
    )
}

const Loaded = ({w}: {w: Weights}) => {
    const t = useTr()
    const [vocabulary, symbols] = [list(w.about.words), list(w.about.symbols)]
    const [text, setText] = useState(EXAMPLES[0])
    const [command, setCommand] = useState(EXAMPLES[0].split(" "))
    const [chosen, setChosen] = useState(1)
    const [word, setWord] = useState<number | null>(null)
    const {words, states, steps} = useMemo(() => {
        const all = [...command, "."]
        const tokens = all.map((x) => vocabulary.indexOf(x))
        return {words: all, states: encode(w, tokens).states, steps: decode(w, tokens, symbols.indexOf("."))}
        // 두 목록은 weight에 들어 있다.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [command, w])
    const now = Math.min(chosen, steps.length - 1)
    const step = steps[now]
    const view = useMemo((): AttentionStep => {
        const p = softmax(step.scores)
        return {
            words, states, weights: step.weights, query: step.before, context: step.context, state: step.state,
            predictions: symbols.map((char, i) => ({char, probability: p[i]})).sort((a, b) => b.probability - a.probability),
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [words, states, step])
    const edit = (value: string) => {
        setText(value)
        const next = value.toLowerCase().split(/\s+/).filter(Boolean)
        if (!isCommand(next) || next.length > LIMIT) return
        setCommand(next)
        setChosen(0)
        setWord(null)
    }
    const parsed = text.toLowerCase().split(/\s+/).filter(Boolean)
    const usable = isCommand(parsed) && parsed.length <= LIMIT
    const got = steps.map((s) => symbols[s.symbol]).filter((s) => s !== ".")
    const right = got.join("") === execute(command).join("")
    // 고르지 않았으면 weight가 가장 큰 단어를 보인다.
    const j = word ?? step.weights.indexOf(Math.max(...step.weights))
    return (
        <>
            <input className="command" value={text} spellCheck={false} onChange={(e) => edit(e.target.value)} aria-label={t("Command", "명령")}/>
            {!usable && <p className="notice small">{t(
                `A command consists of walk, back, left or right, each optionally followed by twice or thrice, joined by then or after (at most ${LIMIT} words).`,
                `명령은 walk, back, left, right와 그 뒤의 twice, thrice로 이루어지며 then이나 after로 연결한다(최대 ${LIMIT}단어).`)}</p>}
            <div className="row">
                {EXAMPLES.map((x) => <button key={x} className="chip" onClick={() => edit(x)}>{x}</button>)}
                <button className="chip" onClick={() => edit(sample(4).join(" "))}>{t("random", "무작위")}</button>
            </div>
            <CommandView step={view} word={j} onPick={setWord}/>
            <div className="formula">
                <small>{t(`output step ${now + 1}, word “${words[j]}”`, `출력 step ${now + 1}, 단어 “${words[j]}”`)}</small>
                <M x={`e_{${now + 1},${j + 1}} = \\frac{q_{${now + 1}}^{\\top} k_{${j + 1}}}{\\sqrt{d}} = ${step.logits[j].toFixed(2)}, \\quad \\alpha_{${now + 1},${j + 1}} = \\frac{\\exp e_{${now + 1},${j + 1}}}{\\sum_{i} \\exp e_{${now + 1},i}} = ${step.weights[j].toFixed(3)}`}/>
            </div>
            <p className="hint">{t(
                "Figure 1. Cross-attention at the selected output step. The previous decoder state supplies the query, which is compared with every encoder state. The resulting weights form a weighted sum of the values, the context vector, from which the decoder computes its next state and the next action. Line width is proportional to the weight. Selecting an encoder state displays the computation of its weight.",
                "그림 1. 선택한 출력 step의 cross-attention. 이전 decoder state에서 얻은 query를 모든 encoder state와 비교한다. 여기서 얻은 weight로 value의 가중합인 context 벡터를 만들고, decoder는 이로부터 다음 상태와 다음 동작을 계산한다. 선의 굵기는 weight에 비례한다. Encoder state를 선택하면 해당 weight의 계산식이 표시된다.")}</p>
            <div className="alignment" style={{gridTemplateColumns: `repeat(${words.length + 1}, max-content)`}}>
                <span/>
                {words.map((x, i) => <span key={i}>{x}</span>)}
                {steps.map((s, i) => [
                    <button key={`a${i}`} className={i === now ? "on" : undefined} onClick={() => setChosen(i)}>{symbols[s.symbol]}</button>,
                    ...words.map((_, k) => <span key={`${i} ${k}`} title={s.weights[k].toFixed(3)} style={{background: css(heat(s.weights[k]))}}/>),
                ])}
            </div>
            <p className="hint">{t(
                "Figure 2. Attention weights for the whole output. Rows are output steps and columns are words; dark is 0 and yellow is 1. Selecting a row label changes the step shown in Figure 1.",
                "그림 2. 전체 출력에 대한 attention weight. 행은 출력 step, 열은 단어이며, 어두운 색은 0, 노란색은 1이다. 행의 이름을 선택하면 그림 1의 step이 바뀐다.")}</p>
            <div className="bench">
                <p className="verdict">{t("output", "출력")} <code>{got.join(" ") || "–"}</code><br/>
                    <span className={right ? "good" : "bad"}>{right
                        ? t("matches the correct sequence", "정답과 일치")
                        : t(`incorrect; the answer is ${execute(command).join(" ")}`, `오답. 정답은 ${execute(command).join(" ")}`)}</span></p>
                <Route actions={got} upTo={now + 1}/>
            </div>
        </>
    )
}

const CommandLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("commands_attention")
    return (
        <section className="lab">
            {weights ? <Loaded w={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default CommandLab
