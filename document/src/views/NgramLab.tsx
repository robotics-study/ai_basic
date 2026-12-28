import {useMemo, useState} from "react"
import {encode, END, Method, NGram, vocabulary, words} from "../engine/ngram"
import {useTr} from "../i18n"
import {M} from "../ui/math"
import Range from "../ui/Range"

const CORPUS = "the robot picks the red cube\nthe robot drops the red cube\nthe robot picks the blue ball\nthe arm moves to the table"
const TEST = "the arm picks the red ball"
const LONGEST = 1200                // 글이 길면 입력할 때마다 다시 세는 시간이 길어진다

const METHODS: Array<{id: Method; name: string; symbol: string; range: [number, number, number]; start: number}> = [
    {id: "mle", name: "maximum likelihood", symbol: "", range: [0, 0, 1], start: 0},
    {id: "add", name: "add-k", symbol: "k", range: [0.05, 2, 0.05], start: 1},
    {id: "interpolation", name: "interpolation", symbol: "\\lambda", range: [0.05, 0.95, 0.05], start: 0.7},
    {id: "kneser-ney", name: "Kneser–Ney", symbol: "D", range: [0.05, 1, 0.05], start: 0.75},
]

// 줄마다 문장 하나이고, 문장의 앞뒤에 끝 표시를 둔다.
const sentences = (text: string): string[] => [END, ...text.split("\n").map(words).filter((w) => w.length).flatMap((w) => [...w, END])]

const NgramLab = () => {
    const t = useTr()
    const [corpus, setCorpus] = useState(CORPUS)
    const [test, setTest] = useState(TEST)
    const [order, setOrder] = useState(2)
    const [chosen, setChosen] = useState(0)
    const [values, setValues] = useState(METHODS.map((m) => m.start))
    const {id, symbol, range} = METHODS[chosen]
    const value = values[chosen]
    const {known, model} = useMemo(() => {
        const tokens = sentences(corpus)
        const list = vocabulary(tokens, Infinity)
        return {known: list, model: new NGram(encode(tokens, list), order, list.length)}
    }, [corpus, order])
    const asked = encode(sentences(test), known)
    const rows = asked.slice(order - 1).map((word, i) => {
        const context = asked.slice(i, i + order - 1)
        const level = model.raw[order - 1]
        return {
            context, word, p: model.probability(context, word, id, value),
            count: level.counts.get([...context, word].join(" ")) ?? 0, total: level.total.get(context.join(" ")) ?? 0,
        }
    })
    const perplexity = rows.length ? model.perplexity(asked, id, value) : NaN
    const name = (w: number) => known[w]
    return (
        <section className="lab">
            <div className="pair">
                <label>{t("Training text, one sentence per line", "학습 글. 한 줄에 문장 하나")}
                    <textarea value={corpus} rows={5} maxLength={LONGEST} spellCheck={false} onChange={(e) => setCorpus(e.target.value)}/></label>
                <label>{t("Test sentence", "시험 문장")}
                    <textarea value={test} rows={5} maxLength={200} spellCheck={false} onChange={(e) => setTest(e.target.value)}/></label>
            </div>
            <div className="row">
                {METHODS.map((m, i) => <button key={m.id} className={i === chosen ? "chip on" : "chip"} onClick={() => setChosen(i)}>{m.name}</button>)}
                <button className="chip" onClick={() => {
                    setCorpus(CORPUS)
                    setTest(TEST)
                    setOrder(2)
                    setValues(METHODS.map((m) => m.start))
                }}>{t("Reset", "초기화")}</button>
            </div>
            <div className="row">
                <Range name={t("order n", "차수 n")} value={order} range={[1, 4, 1]} onChange={setOrder}><M x={`n = ${order}`}/></Range>
                {symbol && <Range name={METHODS[chosen].name} value={value} range={range} onChange={(v) => setValues(values.map((old, i) => (i === chosen ? v : old)))}>
                    <M x={`${symbol} = ${value.toFixed(2)}`}/></Range>}
                <span role="status">{Number.isNaN(perplexity)
                    ? t("The test sentence is shorter than n.", "시험 문장이 n보다 짧다.")
                    : <>perplexity <M x={Number.isFinite(perplexity) ? `= ${perplexity.toFixed(2)}` : "= \\infty"}/></>}</span>
            </div>
            <div className="table-scroll">
                <table>
                    <thead><tr><th>{t("context", "context")}</th><th>{t("next word", "다음 단어")}</th><th>{t("count / count of the context", "횟수 / context의 횟수")}</th><th>{t("probability", "확률")}</th></tr></thead>
                    <tbody>{rows.map((r, i) => (
                        <tr key={i}><td>{r.context.map(name).join(" ") || "–"}</td><th>{name(r.word)}</th><td>{r.count} / {r.total}</td>
                            <td><span className="prob-cell" style={{width: 90 * r.p}}/>{r.p === 0 ? "0" : r.p.toFixed(3)}</td></tr>
                    ))}</tbody>
                </table>
            </div>
            <p className="hint">{t(
                `Figure 1. An n-gram model trained on the text in the first box, with a vocabulary of ${known.length} entries including <unk>. The table lists every factor of the probability of the test sentence. Words that do not occur in the training text are replaced by <unk>.`,
                `그림 1. 첫째 칸의 글로 학습한 n-gram 모델. Vocabulary는 <unk>를 포함하여 ${known.length}개이다. 표는 시험 문장의 확률을 이루는 모든 인자를 나타낸다. 학습 글에 없는 단어는 <unk>로 바꾼다.`)}</p>
        </section>
    )
}

export default NgramLab
