import {useEffect, useMemo, useState} from "react"
import {Tokenizer} from "../engine/bpe"
import {LlmPosition, run} from "../engine/llm"
import {instruction, merge, product, prompt, singularValues, used} from "../engine/lora"
import {pick} from "../engine/reasoning"
import {Rng} from "../engine/rng"
import {softmax, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import Range from "../ui/Range"
import {useWeights} from "../ui/useWeights"
import LoraView, {LoraPicture} from "./LoraView"

const REQUESTS = ["dog, ball, park", "boat, fish, water", "cat, tree, climbed", "robot, broken, help"]
const LONGEST = 60                  // 생성하는 token의 최대 수
const BLOCKS = [0, 1, 2, 3]

interface Writing {
    tokens: number[]
    positions: LlmPosition[]
    finished: boolean
}

const Loaded = ({base, adapters}: {base: Weights; adapters: Weights}) => {
    const t = useTr()
    const tokenizer = useMemo(() => new Tokenizer(base.about.merges as Array<[string, string]>), [base])
    const ranks = adapters.about.ranks as number[]
    const alpha = Number(adapters.about.alpha)
    const [rank, setRank] = useState(8)
    const [strength, setStrength] = useState(1)
    const [request, setRequest] = useState(REQUESTS[0])
    const [temperature, setTemperature] = useState(0.7)
    const [matrix, setMatrix] = useState<"q" | "v">("q")
    const [block, setBlock] = useState(0)
    const [seed, setSeed] = useState(1)
    const [writing, setWriting] = useState(false)
    const [state, setState] = useState<Writing | null>(null)

    const words = useMemo(() => (request.toLowerCase().match(/[a-z]+/g) ?? []).slice(0, 5), [request])
    const w = useMemo(() => merge(base, adapters, `r${rank}.`, strength * alpha / rank), [base, adapters, rank, strength, alpha])
    const start = useMemo(() => (words.length > 1 ? prompt(tokenizer, words) : []), [tokenizer, words])

    // 설정이 바뀌면 앞의 key와 value를 다시 쓸 수 없으므로 처음부터 쓴다.
    useEffect(() => {
        setState(null)
        if (!writing || !start.length) return
        const rng = new Rng(seed)
        const now: Writing = {tokens: [...start], positions: [], finished: false}
        let timer = 0
        const advance = () => {
            const stop = performance.now() + 20
            while (!now.finished && performance.now() < stop) {
                now.positions = run(w, now.tokens.slice(0, now.positions.length + 1), now.positions)
                if (now.positions.length < now.tokens.length) continue
                const {scores} = now.positions[now.positions.length - 1]
                const next = temperature ? pick(softmax(scores.map((z) => z / temperature)), rng.uniform()) : scores.indexOf(Math.max(...scores))
                now.finished = next === 0 || now.tokens.length - start.length >= LONGEST
                if (next !== 0) now.tokens.push(next)
            }
            setState({...now})
            if (!now.finished) timer = window.setTimeout(advance, 0)
        }
        timer = window.setTimeout(advance, 80)
        return () => clearTimeout(timer)
    }, [w, start, seed, writing, temperature])

    const picture = useMemo((): LoraPicture => {
        const name = `b${block}.${matrix}`
        const [a, b] = ["A", "B"].map((x) => adapters.tensors[`r${rank}.${name}.${x}`])
        const grid = ({shape, data}: {shape: number[]; data: ArrayLike<number>}) => ({rows: shape[0], cols: shape[1], data})
        const s = strength * alpha / rank
        return {
            name: `W (block ${block + 1}, ${matrix})`, base: grid(base.tensors[name]), a: grid(a), b: grid(b),
            update: {rows: b.shape[0], cols: a.shape[1], data: product(a, b).map((v) => s * v)},
            singular: singularValues(a, b).map((v) => s * v),
        }
    }, [base, adapters, rank, strength, alpha, block, matrix])

    const text = state ? state.tokens.slice(start.length).map((i) => tokenizer.vocabulary[i]).join("") : ""
    const hits = used(words, text)
    const trained = Object.entries(adapters.tensors).filter(([k]) => k.startsWith(`r${rank}.`)).reduce((sum, [, v]) => sum + v.data.length, 0)
    return (
        <>
            <div className="row">
                <span>rank</span>
                {ranks.map((r) => <button key={r} className={r === rank ? "chip on" : "chip"} onClick={() => setRank(r)}>{r}</button>)}
                <Range name={t("strength of the update", "update의 배율")} value={strength} range={[0, 2, 0.1]} onChange={setStrength}>{t("strength", "배율")} {strength.toFixed(1)}</Range>
                <span>{t(`${trained.toLocaleString("en")} trained parameters`, `학습한 파라미터 ${trained.toLocaleString("en")}개`)}</span>
            </div>
            <div className="row">
                {BLOCKS.map((i) => <button key={i} className={i === block ? "chip on" : "chip"} onClick={() => setBlock(i)}>block {i + 1}</button>)}
                {(["q", "v"] as const).map((m) => <button key={m} className={m === matrix ? "chip on" : "chip"} onClick={() => setMatrix(m)}>{m === "q" ? "query" : "value"}</button>)}
            </div>
            <LoraView picture={picture}/>
            <div className="row">
                <input className="command" style={{maxWidth: 260}} value={request} maxLength={60} spellCheck={false} aria-label={t("Words of the request", "요청할 단어")} onChange={(e) => setRequest(e.target.value)}/>
                {REQUESTS.map((x) => <button key={x} className={x === request ? "chip on" : "chip"} onClick={() => setRequest(x)}>{x}</button>)}
            </div>
            <div className="row">
                <button className="primary" disabled={!start.length} onClick={() => {
                    if (writing) setSeed(seed + 1)
                    setWriting(true)
                }}>{writing ? t("Generate another answer", "다른 답 생성") : t("Generate", "생성")}</button>
                <button className="chip" disabled={!writing} onClick={() => setWriting(false)}>{t("Clear", "지우기")}</button>
                <Range name="temperature" value={temperature} range={[0, 1.5, 0.1]} onChange={setTemperature}>temperature {temperature.toFixed(1)}</Range>
            </div>
            <div className="answer">
                <p><b>User:</b> {words.length > 1 ? instruction(words) : t("Enter at least two words.", "단어를 두 개 이상 입력한다.")}</p>
                <p><b>Assistant:</b>{text.split(/([A-Za-z]+)/).map((x, i) => (words.includes(x.toLowerCase()) ? <mark key={i}>{x}</mark> : x))}{state?.finished && state.tokens.length - start.length < LONGEST ? <code> {"<|endoftext|>"}</code> : null}</p>
            </div>
            {words.length > 1 && <p className="hint" role="status">{words.map((x, i) => `${x} ${hits[i] ? "✓" : "–"}`).join(", ")}</p>}
            <p className="hint">{t(
                "Figure 1. One adapted matrix of the language model. The frozen matrix W stands on the left. To its right are the trained factors with the scale s, their product in the color scale of W, and the singular values of this product. Below, the model with the chosen adapter answers a request. Strength 0 gives the pretrained model. Requested words that occur in the answer are marked.",
                "그림 1. Language model에서 update를 더한 행렬 하나. 왼쪽은 고정된 행렬 W이다. 그 오른쪽에 배율 s를 곱한 인자 B와 인자 A, W와 같은 색 눈금으로 나타낸 두 인자의 곱, 그 singular value를 놓았다. 아래에서는 선택한 adapter를 더한 모델이 요청에 답한다. 배율이 0이면 pretrained 모델이다. 답에 나온 요청 단어를 표시한다.")}</p>
        </>
    )
}

const LoraLab = () => {
    const t = useTr()
    const [base, adapters] = [useWeights("story_llm"), useWeights("story_lora")]
    return (
        <section className="lab">
            {base.weights && adapters.weights ? <Loaded base={base.weights} adapters={adapters.weights}/>
                : <p className="notice">{base.error ?? adapters.error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default LoraLab
