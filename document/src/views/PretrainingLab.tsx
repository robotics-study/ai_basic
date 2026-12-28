import {useCallback, useEffect, useMemo, useState} from "react"
import {encode, words as split} from "../engine/ngram"
import {distribution, forward, generateSpan, Kind, query, ranked, scoring, SPECIAL} from "../engine/pretraining"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {useWeights} from "../ui/useWeights"
import PretrainingView, {Cell} from "./PretrainingView"

const TEXTS = [
    "tom was sad because he lost his red ball .",
    "the cat saw a big dog and ran up the tree .",
    "lily opened the box and found a new toy inside .",
    "she was thirsty , so her mom gave her some water .",
]
const LONGEST = 20                  // 단어의 수
const CANDIDATES = 40               // causal 모델로 전체 문장의 확률을 비교할 단어의 수
const SHOWN = 5
const KINDS: Array<[Kind, string]> = [["masked", "masked"], ["causal", "causal"], ["span", "span corruption"]]
const HEADS = [0, 1, 2, 3]

type Models = Record<Kind, Weights>
type Scored = Array<[number, number]>

const Loaded = ({models}: {models: Models}) => {
    const t = useTr()
    const known = models.masked.about.vocabulary as string[]
    const size = known.length - SPECIAL.length
    const [text, setText] = useState(TEXTS[0])
    const [blank, setBlank] = useState(8)
    const [kind, setKind] = useState<Kind>("masked")
    const [head, setHead] = useState(0)
    const [cell, setCell] = useState<Cell | null>(null)
    const [scored, setScored] = useState<Scored | null>(null)

    const written = useMemo(() => split(text).slice(0, LONGEST), [text])
    const ids = useMemo(() => encode(written, known.slice(0, size)), [written, known, size])
    // Causal 모델은 첫 단어를 예측하지 않으므로 빈칸은 둘째 단어부터 둘 수 있다.
    const at = Math.min(Math.max(blank, 1), ids.length - 1)
    const enough = ids.length >= 3

    const results = useMemo(() => {
        if (!enough) return null
        const one = (k: Kind) => {
            const q = query(ids, at, k, size)
            // Causal 모델에는 문장 전체를 넣는다. 빈칸 앞의 위치는 뒤의 단어를 읽지 못하므로 예측은 같다.
            const tokens = k === "causal" ? ids : q.tokens
            const trace = forward(models[k], tokens, k, q.shared)
            const p = distribution(trace, q.at, size)
            return {tokens, at: q.at, shared: q.shared, trace, p, top: ranked(p).slice(0, SHOWN)}
        }
        return {masked: one("masked"), causal: one("causal"), span: one("span"), text: generateSpan(models.span, ids, at, size, 5)}
    }, [models, ids, at, size, enough])

    // 후보마다 문장 전체를 다시 계산하므로 몇 개씩 나누어 한다.
    useEffect(() => {
        setScored(null)
        if (!enough) return
        const work = scoring(models.causal, ids, at, size, CANDIDATES)
        let timer = 0
        const advance = () => {
            for (let i = 0; i < 2; i++) {
                const next = work.next()
                if (next.done) return setScored(next.value)
            }
            timer = window.setTimeout(advance, 0)
        }
        timer = window.setTimeout(advance, 150)
        return () => clearTimeout(timer)
    }, [models, ids, at, size, enough])

    const shown = results?.[kind]
    const picture = useMemo(() => shown && ({
        names: shown.tokens.map((w) => known[w]), at: shown.at, cell,
        weights: shown.trace.weights.map((block) => block[head]),
        allowed: (reader: number, source: number) => kind === "masked" || source <= reader || source < shown.shared,
        predictions: shown.top.map((w) => ({char: known[w], probability: shown.p[w]})),
    }), [shown, cell, head, kind, known])
    const choose = useCallback((c: Cell) => setCell(c), [])
    const change = (next: Kind) => {
        setKind(next)
        setCell(null)
    }
    const list = (title: string, rows: Scored) => (
        <div>
            <p className="hint">{title}</p>
            {rows.map(([w, p]) => <div key={w} className="prob"><code style={{fontWeight: w === ids[at] ? 700 : 400}}>{known[w]}</code>
                <span><i style={{width: `${100 * p}%`}}/></span>{(100 * p).toFixed(0)}%</div>)}
        </div>
    )
    const picked = cell && shown && cell.reader < shown.tokens.length && cell.source < shown.tokens.length ? cell : null
    return (
        <>
            <input className="command" value={text} maxLength={160} spellCheck={false} aria-label={t("Sentence", "문장")} onChange={(e) => {
                setText(e.target.value)
                setCell(null)
            }}/>
            <div className="row">{TEXTS.map((x, i) => <button key={x} className={x === text ? "chip on" : "chip"} onClick={() => {
                setText(x)
                setCell(null)
            }}>{t(`sentence ${i + 1}`, `문장 ${i + 1}`)}</button>)}</div>
            <div className="row">
                <span>{t("Blank:", "빈칸:")}</span>
                <span className="reading">{ids.map((w, i) => (
                    <button key={i} disabled={i === 0} className={enough && i === at ? "on" : undefined} onClick={() => {
                        setBlank(i)
                        setCell(null)
                    }}>{w ? known[w] : `${written[i]} (<unk>)`}{"\u00a0"}</button>
                ))}</span>
            </div>
            {!enough && <p role="status">{t("Enter at least three words.", "단어를 세 개 이상 입력한다.")}</p>}
            <div className="row">
                {KINDS.map(([k, name]) => <button key={k} className={k === kind ? "chip on" : "chip"} onClick={() => change(k)}>{name}</button>)}
                <span>head</span>
                {HEADS.map((h) => <button key={h} className={h === head ? "chip on" : "chip"} onClick={() => setHead(h)}>{h + 1}</button>)}
            </div>
            {picture && <PretrainingView picture={picture} onChoose={choose}/>}
            <div className="formula" aria-live="polite">{picked && shown && picture ? (
                picture.allowed(picked.reader, picked.source)
                    ? t(`Block ${picked.block + 1}, head ${head + 1}: position ${picked.reader + 1} (${picture.names[picked.reader]}) reads position ${picked.source + 1} (${picture.names[picked.source]}) with weight ${picture.weights[picked.block][picked.reader][picked.source].toFixed(3)}.`,
                        `Block ${picked.block + 1}, head ${head + 1}: 위치 ${picked.reader + 1}(${picture.names[picked.reader]})이 위치 ${picked.source + 1}(${picture.names[picked.source]})을 읽는 weight는 ${picture.weights[picked.block][picked.reader][picked.source].toFixed(3)}이다.`)
                    : t(`The mask does not allow position ${picked.reader + 1} (${picture.names[picked.reader]}) to read position ${picked.source + 1} (${picture.names[picked.source]}).`,
                        `Mask 때문에 위치 ${picked.reader + 1}(${picture.names[picked.reader]})은 위치 ${picked.source + 1}(${picture.names[picked.source]})을 읽지 못한다.`)
            ) : t("Select a cell to read its weight.", "칸을 선택하면 weight가 표시된다.")}</div>
            {results && <div className="columns">
                {list("masked: p(w | left, right)", results.masked.top.map((w) => [w, results.masked.p[w]]))}
                {list("causal: p(w | left)", results.causal.top.map((w) => [w, results.causal.p[w]]))}
                {scored ? list("causal: p(left, w, right)", scored.slice(0, SHOWN)) : <div><p className="hint">causal: p(left, w, right)</p><p className="hint">{t("Computing…", "계산 중…")}</p></div>}
                <div>
                    {list("span corruption", results.span.top.map((w) => [w, results.span.p[w]]))}
                    <p className="hint">{t("generated span: ", "생성한 span: ")}<code>{results.text.map((w) => known[w]).join(" ") || "∅"}</code></p>
                </div>
            </div>}
            <p className="hint">{t(
                `Figure 1. The blank is filled by three models of the same size, trained on the same text with different objectives. The planes show the attention weights of one head in both blocks. A row is a position that reads, a column a position that is read, and gray cells are excluded by the mask. The red row belongs to the position whose output predicts the blank. The third list below normalizes the probability of the complete sentence over the ${CANDIDATES} words that the causal model finds most probable after the left context.`,
                `그림 1. 같은 글에서 서로 다른 목적함수로 학습한, 크기가 같은 세 모델이 빈칸을 채운다. 판은 두 block에서 head 하나의 attention weight를 나타낸다. 행은 읽는 위치, 열은 읽히는 위치이고 회색 칸은 mask가 제외한 칸이다. 붉은 행은 빈칸을 예측하는 위치이다. 아래의 셋째 목록은 왼쪽 문맥 다음에 올 확률이 큰 단어 ${CANDIDATES}개에 대해 문장 전체의 확률을 normalize한 값이다.`)}</p>
        </>
    )
}

const PretrainingLab = () => {
    const t = useTr()
    const [masked, causal, span] = [useWeights("pretrained_masked"), useWeights("pretrained_causal"), useWeights("pretrained_span")]
    const models = useMemo(() => (masked.weights && causal.weights && span.weights
        ? {masked: masked.weights, causal: causal.weights, span: span.weights} : null), [masked.weights, causal.weights, span.weights])
    return (
        <section className="lab">
            {models ? <Loaded models={models}/> : <p className="notice">{masked.error ?? causal.error ?? span.error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default PretrainingLab
