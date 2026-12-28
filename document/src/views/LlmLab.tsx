import {useCallback, useEffect, useMemo, useState} from "react"
import {Tokenizer} from "../engine/bpe"
import {LlmPosition, run} from "../engine/llm"
import {softmax, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {Prediction} from "../ui/flow"
import {M} from "../ui/math"
import {visible} from "../ui/tiles"
import {usePrefix} from "../ui/usePrefix"
import {useWeights} from "../ui/useWeights"
import LlmView, {HEADS, LlmBlockData, WINDOW} from "./LlmView"

const START = "Once upon a time, there was a little girl named Lily. She"
const show = (token: string) => [...token].map(visible).join("")

// 확률이 큰 순서로 누적하여 p에 처음 도달할 때까지의 후보만 남긴다.
export const nucleus = (probs: Float64Array, p: number): Set<number> => {
    const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a])
    const kept = new Set<number>()
    let total = 0
    for (const i of order) {
        if (total >= p) break
        kept.add(i)
        total += probs[i]
    }
    return kept
}

const Loaded = ({w}: {w: Weights}) => {
    const t = useTr()
    const tokenizer = useMemo(() => new Tokenizer((w.about.merges as Array<[string, string]>)), [w])
    const limit = Number(w.about.context)
    const [text, setText] = useState(START)
    const [writing, setWriting] = useState(false)
    const [chosen, setChosen] = useState<number | null>(null)
    const [end, setEnd] = useState<number | null>(null)
    const [temperature, setTemperature] = useState(0.8)
    const [topP, setTopP] = useState(0.9)
    const [block, setBlock] = useState(0)
    const [head, setHead] = useState(0)
    const [picked, setPicked] = useState<number | null>(null)
    const all = useMemo(() => tokenizer.encode(text), [tokenizer, text])
    const tokens = useMemo(() => all.slice(0, limit), [all, limit])
    const positions = usePrefix(tokens, (x, known: LlmPosition[]) => run(w, x, known))
    const depth = positions[0].blocks.length
    // 창의 끝과 읽는 token을 따로 둔다. head 판을 클릭해도 창은 움직이지 않는다.
    const end_ = Math.min(end ?? tokens.length - 1, tokens.length - 1)
    const now = Math.min(chosen ?? end_, end_)
    const full = tokens.length >= limit

    const probs = useMemo(() => softmax(positions[now].scores.map((s) => s / temperature)), [positions, now, temperature])
    const kept = useMemo(() => nucleus(probs, topP), [probs, topP])
    const last = useMemo(() => softmax(positions[positions.length - 1].scores.map((s) => s / temperature)), [positions, temperature])
    const ranked = useMemo(() => [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 10), [probs])
    const predictions = useMemo((): Prediction[] => ranked.map((i) => ({char: show(tokenizer.vocabulary[i]), probability: probs[i], excluded: !kept.has(i)})),
        [ranked, probs, kept, tokenizer])

    const from = Math.max(0, end_ - WINDOW + 1)
    const data = useMemo((): LlmBlockData => {
        const traces = positions.slice(from, end_ + 1).map((p) => p.blocks[block])
        const me = traces[now - from]
        return {
            tokens: tokens.slice(from, end_ + 1).map((i) => show(tokenizer.vocabulary[i])), reader: now - from,
            into: traces.map((x) => x.into), mixed: traces.map((x) => x.mixed), out: traces.map((x) => x.out),
            keys: [0, 1].map((g) => traces.map((x) => x.keys[g])),
            weights: Array.from({length: HEADS}, (_, h) => traces.map((x) => x.weights[h].subarray(from))),
            gate: me.gate, up: me.up, hidden: me.hidden,
            predictions: block === depth - 1 ? predictions : null,
        }
    }, [positions, tokens, from, end_, now, block, depth, predictions, tokenizer])
    const share = positions[now].blocks[block].weights[head]
    const inside = share.subarray(from, now + 1)
    const source = Math.min(picked ?? inside.indexOf(Math.max(...inside)), now - from)
    const pick = useCallback((h: number, reader: number, column: number) => {
        setHead(h)
        if (column > reader || from + reader > end_) return
        setChosen(from + reader)
        setPicked(column)
    }, [from, end_])
    const focus = (i: number | null) => {
        setEnd(i)
        setChosen(i)
        setPicked(null)
    }

    useEffect(() => {
        if (!writing) return
        if (full) {
            setWriting(false)
            return
        }
        const timer = setTimeout(() => {
            const pool = nucleus(last, topP)
            const total = [...pool].reduce((s, i) => s + last[i], 0)
            let u = Math.random() * total
            const next = [...pool].find((i) => (u -= last[i]) < 0) ?? [...pool][0]
            focus(null)
            setText(text + tokenizer.vocabulary[next])
        }, 70)
        return () => clearTimeout(timer)
    }, [writing, full, text, last, topP, tokenizer])

    const j = from + source
    const quoted = (i: number) => `“${show(tokenizer.vocabulary[tokens[i]])}”`
    const group = Math.floor(head / 2) + 1
    return (
        <>
            <div className="row">
                {Array.from({length: depth}, (_, i) => (
                    <button key={i} className={i === block ? "chip on" : "chip"} onClick={() => setBlock(i)}>block {i + 1}</button>
                ))}
                <span>·</span>
                {Array.from({length: HEADS}, (_, i) => (
                    <button key={i} className={i === head ? "chip on" : "chip"} onClick={() => {
                        setHead(i)
                        setPicked(null)
                    }}>head {i + 1}</button>
                ))}
            </div>
            <LlmView data={data} head={head} source={source} onPick={pick}/>
            <div className="formula">
                <small>{t(`block ${block + 1}, query head ${head + 1} with key-value group ${group}: token ${now + 1} ${quoted(now)} attends to token ${j + 1} ${quoted(j)}`,
                    `block ${block + 1}, query head ${head + 1}(key-value group ${group}): token ${now + 1} ${quoted(now)}가 token ${j + 1} ${quoted(j)}를 참조`)}</small>
                <M x={`\\alpha_{${now + 1},${j + 1}} = \\operatorname{softmax}_j\\!\\left( \\frac{(R_{${now + 1}} q_{${now + 1}})^{\\top} (R_{${j + 1}} k^{(${group})}_{${j + 1}})}{\\sqrt{${40}}} \\right) = ${share[j].toFixed(3)}`}/>
            </div>
            <div className="tokens" aria-label={t("Tokens", "token")}>
                {tokens.map((id, i) => (
                    <button key={i} className={i === now ? "on" : undefined} onClick={() => focus(i)}
                            title={`#${id}`} style={i <= now ? {boxShadow: `inset 0 -1.5em rgb(234 179 8 / ${Math.min(share[i] ?? 0, 1) * 0.85})`} : undefined}>
                        {show(tokenizer.vocabulary[id])}</button>
                ))}
            </div>
            <p className="hint">{t(
                `${text.length} characters, ${all.length} tokens (${(text.length / Math.max(all.length, 1)).toFixed(2)} characters per token). Each box is one token; selecting a box changes the position shown in Figure 1, and its shading shows the weights of the selected head.`,
                `${text.length}글자, token ${all.length}개(token당 ${(text.length / Math.max(all.length, 1)).toFixed(2)}글자). 상자 하나가 token 하나이다. 상자를 선택하면 그림 1의 위치가 바뀌고, 음영은 선택한 head의 weight이다.`)}</p>
            <p className="hint">{t(
                "Figure 1. One block of the language model. Each row of a plane is a token. Query heads 1 and 2 share the keys and values of group 1, and heads 3 and 4 those of group 2. The feed-forward network multiplies SiLU(gate) and up component by component. Gray bars are candidates excluded by top-p sampling.",
                "그림 1. Language model의 block 하나. 판의 한 행은 token 하나이다. Query head 1, 2는 group 1의 key와 value를, head 3, 4는 group 2의 key와 value를 함께 쓴다. Feed-forward network는 SiLU(gate)와 up을 성분별로 곱한다. 회색 막대는 top-p sampling에서 제외된 후보이다.")}</p>
            <textarea value={text} rows={3} spellCheck={false} aria-label={t("Input text", "입력 글")} onChange={(e) => {
                setWriting(false)
                focus(null)
                if (e.target.value) setText(e.target.value)
            }}/>
            <div className="row">
                <button className="primary" onClick={() => {
                    if (full) setText(START)
                    setWriting(!writing)
                }}>{writing ? t("Stop", "정지") : full ? t("Generate again", "처음부터 다시 생성") : t("Generate", "생성")}</button>
                <button className="chip" onClick={() => setText(START)}>{t("Reset", "초기화")}</button>
                <label>temperature <input type="range" min={0.2} max={1.5} step={0.1} value={temperature}
                                          onChange={(e) => setTemperature(Number(e.target.value))}/> {temperature.toFixed(1)}</label>
                <label>top-p <input type="range" min={0.1} max={1} step={0.05} value={topP}
                                    onChange={(e) => setTopP(Number(e.target.value))}/> {topP.toFixed(2)}</label>
                {full && <span role="status">{t(`The context of ${limit} tokens is full.`, `context ${limit} token이 가득 찼다.`)}</span>}
            </div>
            <div className="prob-list">
                <p className="hint">{t(`Next-token distribution at token ${now + 1} (${kept.size} ${kept.size === 1 ? "candidate" : "candidates"} kept by top-p)`, `token ${now + 1} 다음 token의 분포(top-p sampling으로 남은 후보 ${kept.size}개)`)}</p>
                {ranked.map((i) => (
                    <div key={i} className={kept.has(i) ? "prob" : "prob out"}><code>{show(tokenizer.vocabulary[i])}</code>
                        <span><i style={{width: `${100 * probs[i]}%`}}/></span>{(100 * probs[i]).toFixed(1)}%</div>
                ))}
            </div>
        </>
    )
}

const LlmLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("story_llm")
    return (
        <section className="lab">
            {weights ? <Loaded w={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default LlmLab
