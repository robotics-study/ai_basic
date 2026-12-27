import {useEffect, useMemo, useRef, useState} from "react"
import * as lstm from "../engine/lstm"
import * as rnn from "../engine/rnn"
import {softmax, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import LagChart from "../ui/LagChart"
import {useWeights} from "../ui/useWeights"
import {M} from "../ui/math"
import LayerView, {Kind, Link, PlaneName, StepData, Unit} from "./LayerView"
import {explain, planesOf} from "./unitDetail"

const NONE: Link[] = []
const NAMES: Record<PlaneName, string> = {
    hPrev: "h(t-1)", cPrev: "c(t-1)", h: "h(t)", c: "c(t)",
    forget: "forget gate", input: "input gate", output: "output gate", candidate: "candidate",
}
const LIMIT = 200
const START = "once upon a time, there was a little girl named "

const alphabetOf = (w: Weights) => String(w.about.alphabet)
const show = (c: string) => (c === " " ? "␣" : c === "\n" ? "↵" : c)

const relative = (values: number[]) => values.map((v) => v / values[values.length - 1])

// 같은 글을 이어 쓸 때는 이미 계산한 앞부분을 다시 쓴다.
const usePrefix = <S,>(tokens: number[], run: (tokens: number[], known: S[]) => S[]): S[] => {
    const kept = useRef<{tokens: number[]; steps: S[]}>({tokens: [], steps: []})
    return useMemo(() => {
        const same = kept.current.tokens.findIndex((v, i) => v !== tokens[i])
        const known = kept.current.steps.slice(0, same < 0 ? undefined : same)
        const steps = run(tokens, known)
        kept.current = {tokens, steps}
        return steps
        // run은 weight가 정해지면 바뀌지 않는다.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [tokens])
}

const Loaded = ({kind, models}: {kind: Kind; models: Record<Kind, Weights>}) => {
    const t = useTr()
    const alphabet = alphabetOf(models[kind])
    const [text, setText] = useState(START)
    const [writing, setWriting] = useState(false)
    // 그림에서 고른 step. null이면 글의 마지막 글자를 따라간다.
    const [chosen, setChosen] = useState<number | null>(null)
    const [temperature, setTemperature] = useState(0.6)
    const tokens = useMemo(() => [...text].map((c) => alphabet.indexOf(c)), [text, alphabet])
    const plain = usePrefix(tokens, (x, known: rnn.RnnStep[]) => rnn.run(models.rnn, x, known))
    const gated = usePrefix(tokens, (x, known: lstm.LstmStep[]) => lstm.run(models.lstm, x, known))
    const scores = (kind === "rnn" ? plain : gated)[tokens.length - 1].scores
    const probs = useMemo(() => softmax(scores.map((s) => s / temperature)), [scores, temperature])
    const ranked = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 5)

    // 두 모델 모두 자기가 가장 유력하게 본 글자에 대한 영향을 잰다.
    const reach = useMemo(() => {
        const favourite = (s: Float64Array) => s.indexOf(Math.max(...s))
        return {
            rnn: relative(rnn.influence(models.rnn, plain, favourite(plain[plain.length - 1].scores))),
            lstm: relative(lstm.influence(models.lstm, gated, favourite(gated[gated.length - 1].scores))),
        }
    }, [models, plain, gated])

    const now = Math.min(chosen ?? tokens.length - 1, tokens.length - 1)
    const step = useMemo((): StepData => {
        const p = softmax((kind === "rnn" ? plain : gated)[now].scores.map((z) => z / temperature))
        const order = [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, 10)
        return {
            planes: planesOf(kind, plain, gated, now), token: tokens[now],
            predictions: order.map((k) => ({char: show(alphabet[k]), probability: p[k]})),
        }
    }, [tokens, plain, gated, now, kind, alphabet, temperature])
    const [unit, setUnit] = useState<Unit>({plane: kind === "rnn" ? "h" : "c", k: 119})
    const detail = useMemo(() => explain(kind, models[kind], unit, step, gated[now]), [kind, models, unit, step, gated, now])

    useEffect(() => {
        if (!writing) return
        if (text.length >= LIMIT) {
            setWriting(false)
            return
        }
        const timer = setTimeout(() => {
            let u = Math.random()
            const next = probs.findIndex((p) => (u -= p) < 0)
            setChosen(null)
            setText(text + alphabet[next < 0 ? ranked[0] : next])
        }, 60)
        return () => clearTimeout(timer)
        // ranked는 probs에서 나온다.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [writing, text, probs, alphabet])

    const edit = (value: string) => {
        setWriting(false)
        const clean = [...value.toLowerCase()].filter((c) => alphabet.includes(c)).join("").slice(0, LIMIT)
        setChosen(null)
        if (clean) setText(clean)
    }
    return (
        <>
            <LayerView kind={kind} alphabet={alphabet} step={step} unit={unit} links={detail?.links ?? NONE}
                       usesInput={detail?.usesInput ?? false} onPick={setUnit}/>
            <div className="formula">
                <small>{t(`selected unit: ${NAMES[unit.plane]}, component ${unit.k + 1}`, `선택한 unit: ${NAMES[unit.plane]}의 ${unit.k + 1}번째 성분`)}</small>
                {detail ? <M x={detail.formula}/> : <span>{t("State carried over from the previous step.", "이전 step에서 전달된 상태이다.")}</span>}
            </div>
            <div className="row">
                <button className="chip" disabled={now === 0} onClick={() => setChosen(now - 1)}>{t("← previous step", "← 이전 step")}</button>
                <button className="chip" disabled={now === tokens.length - 1} onClick={() => setChosen(now + 1)}>{t("next step →", "다음 step →")}</button>
                <span className="reading">{[...text].map((c, i) => (
                    <button key={i} className={i === now ? "on" : undefined} aria-label={`step ${i + 1}: ${show(c)}`}
                            onClick={() => setChosen(i)}>{c === " " ? "\u00a0" : show(c)}</button>
                ))}</span>
            </div>
            <p className="hint">{kind === "rnn" ? t(
                "Figure 1. Layers of the RNN at the selected step. The input layer consists of the one-hot character x(t) and the previous hidden state h(t-1). Each plane shows all 256 components; cyan is positive and red is negative. Selecting a unit displays its computation and the 14 components of h(t-1) that contribute most.",
                "그림 1. 선택한 step에서 RNN의 layer. 입력 layer는 글자의 one-hot 벡터 x(t)와 이전 hidden state h(t-1)로 이루어진다. 각 판은 256개 성분 전체이며, 하늘색은 양수, 빨간색은 음수이다. Unit을 선택하면 계산식과, h(t-1)에서 기여가 가장 큰 14개 성분이 표시된다.") : t(
                "Figure 1. Layers of the LSTM at the selected step. The gate layer is computed from x(t) and h(t-1); gates range from dark (0) to yellow (1). The cell c(t) combines c(t-1), the forget and input gates and the candidate, component by component. The hidden state h(t) is the cell filtered by the output gate. Selecting a unit displays its computation and its inputs.",
                "그림 1. 선택한 step에서 LSTM의 layer. Gate layer는 x(t)와 h(t-1)로 계산되며, gate는 0에서 어둡고 1에서 노랗다. Cell c(t)는 c(t-1), forget gate, input gate, candidate를 성분별로 결합한 것이다. Hidden state h(t)는 cell에 output gate를 적용한 것이다. Unit을 선택하면 계산식과 그 입력이 표시된다.")}</p>
            <textarea value={text} rows={3} maxLength={LIMIT} spellCheck={false} onChange={(e) => edit(e.target.value)}
                      aria-label={t("Input text", "입력 글")}/>
            <div className="row">
                <button className="primary" disabled={text.length >= LIMIT} onClick={() => setWriting(!writing)}>
                    {writing ? t("Stop", "정지") : t("Generate", "생성")}
                </button>
                <button className="chip" onClick={() => edit(START)}>{t("Reset", "초기화")}</button>
                <label>temperature <input type="range" min={0.2} max={1.4} step={0.1} value={temperature}
                                          onChange={(e) => setTemperature(Number(e.target.value))}/> {temperature.toFixed(1)}</label>
            </div>
            <div className="bench">
                <div>
                    <p className="hint">{t("Next-character distribution", "다음 글자의 분포")}</p>
                    {ranked.map((i) => (
                        <div key={i} className="prob"><code>{show(alphabet[i])}</code>
                            <span><i style={{width: `${100 * probs[i]}%`}}/></span>{(100 * probs[i]).toFixed(0)}%</div>
                    ))}
                </div>
                <div>
                    <p className="hint">{t("Influence of earlier states", "이전 상태의 influence")}</p>
                    <LagChart series={(kind === "rnn" ? ["rnn"] as const : ["rnn", "lstm"] as const).map((k) => ({
                        name: k.toUpperCase(), color: k === "rnn" ? "#f43f5e" : "#0ea5c6", values: [...reach[k]].reverse(),
                    }))}/>
                </div>
            </div>
        </>
    )
}

const SequenceLab = ({kind}: {kind: Kind}) => {
    const t = useTr()
    const plain = useWeights("story_rnn")
    const gated = useWeights("story_lstm")
    const error = plain.error ?? gated.error
    return (
        <section className="lab">
            {plain.weights && gated.weights
                ? <Loaded kind={kind} models={{rnn: plain.weights, lstm: gated.weights}}/>
                : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default SequenceLab
