import {ReactNode, useEffect, useMemo, useState} from "react"
import {softmax} from "../engine/weights"
import {useTr} from "../i18n"
import {Prediction} from "../ui/flow"
import {visible} from "../ui/tiles"

// 글자 단위 language model의 실험대가 함께 쓰는 입력, step 선택, 생성.

export const START = "once upon a time, there was a little girl named "

export const useWriter = (alphabet: string, limit: number) => {
    const [text, setText] = useState(START)
    const [writing, setWriting] = useState(false)
    // 고른 step. null이면 글의 마지막 글자를 따라간다.
    const [chosen, setChosen] = useState<number | null>(null)
    const [temperature, setTemperature] = useState(0.6)
    const tokens = useMemo(() => [...text].map((c) => alphabet.indexOf(c)), [text, alphabet])
    const replace = (value: string) => {
        setChosen(null)
        if (value) setText(value)
    }
    return {
        alphabet, limit, text, tokens, writing, setWriting, setChosen, temperature, setTemperature, replace,
        now: Math.min(chosen ?? tokens.length - 1, tokens.length - 1),
        edit: (value: string) => {
            setWriting(false)
            replace([...value.toLowerCase()].filter((c) => alphabet.includes(c)).join("").slice(0, limit))
        },
    }
}

export type WriterState = ReturnType<typeof useWriter>

export const topPredictions = (scores: Float64Array, {alphabet, temperature}: WriterState, count: number): Prediction[] => {
    const p = softmax(scores.map((z) => z / temperature))
    return [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, count)
        .map((k) => ({char: visible(alphabet[k]), probability: p[k]}))
}

// 글자를 눌러 step을 고른다. shade는 글자마다 칠할 진하기(0..1)다.
export const Reading = ({writer, shade}: {writer: WriterState; shade?: ArrayLike<number>}) => {
    const t = useTr()
    const {text, now, setChosen} = writer
    return (
        <div className="row">
            <button className="chip" disabled={now === 0} onClick={() => setChosen(now - 1)}>{t("← previous step", "← 이전 step")}</button>
            <button className="chip" disabled={now === text.length - 1} onClick={() => setChosen(now + 1)}>{t("next step →", "다음 step →")}</button>
            <span className="reading">{[...text].map((c, i) => (
                <button key={i} className={i === now ? "on" : undefined} aria-label={`step ${i + 1}: ${visible(c)}`} onClick={() => setChosen(i)}
                        style={shade && i <= now ? {boxShadow: `inset 0 -1.4em rgb(234 179 8 / ${Math.min(shade[i], 1) * 0.85})`} : undefined}>
                    {c === " " ? "\u00a0" : visible(c)}</button>
            ))}</span>
        </div>
    )
}

export const Writer = ({writer, scores, children}: {writer: WriterState; scores: Float64Array; children: ReactNode}) => {
    const t = useTr()
    const {alphabet, limit, text, writing, setWriting, temperature, setTemperature, replace, edit} = writer
    useEffect(() => {
        if (!writing) return
        if (text.length >= limit) {
            setWriting(false)
            return
        }
        const timer = setTimeout(() => {
            const probs = softmax(scores.map((z) => z / temperature))
            let u = Math.random()
            const next = probs.findIndex((p) => (u -= p) < 0)
            replace(text + alphabet[next < 0 ? probs.indexOf(Math.max(...probs)) : next])
        }, 60)
        return () => clearTimeout(timer)
        // 나머지 함수는 상태만 바꾼다.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [writing, text, scores, temperature])
    const full = text.length >= limit
    return (
        <>
            <textarea value={text} rows={3} maxLength={limit} spellCheck={false} onChange={(e) => edit(e.target.value)}
                      aria-label={t("Input text", "입력 글")}/>
            <div className="row">
                <button className="primary" onClick={() => {
                    if (full) edit(START)
                    setWriting(!writing)
                }}>
                    {writing ? t("Stop", "정지") : full ? t("Generate again", "처음부터 다시 생성") : t("Generate", "생성")}
                </button>
                <button className="chip" onClick={() => edit(START)}>{t("Reset", "초기화")}</button>
                <label>temperature <input type="range" min={0.2} max={1.4} step={0.1} value={temperature}
                                          onChange={(e) => setTemperature(Number(e.target.value))}/> {temperature.toFixed(1)}</label>
                {full && <span role="status">{t(`The maximum length of ${limit} characters has been reached.`, `최대 길이인 ${limit}글자에 도달했다.`)}</span>}
            </div>
            <div className="bench">
                <div>
                    <p className="hint">{t("Next-character distribution", "다음 글자의 분포")}</p>
                    {topPredictions(scores, writer, 5).map(({char, probability}) => (
                        <div key={char} className="prob"><code>{char}</code>
                            <span><i style={{width: `${100 * probability}%`}}/></span>{(100 * probability).toFixed(0)}%</div>
                    ))}
                </div>
                <div>{children}</div>
            </div>
        </>
    )
}
