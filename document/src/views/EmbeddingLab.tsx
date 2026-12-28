import {useCallback, useMemo, useState} from "react"
import {Vectors} from "../engine/embeddings"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {useWeights} from "../ui/useWeights"
import EmbeddingView, {EmbeddingPicture} from "./EmbeddingView"

const COLORS = {query: "#f43f5e", near: "#0ea5c6", answer: "#f59e0b"}
const WORDS = ["dog", "red", "ran", "happy", "car", "ring", "robot"]
// 본문의 표와 같은 관계에서 고른 질문. 틀린 답이 나오는 질문도 있다.
const QUESTIONS = ["boy girl he", "man woman king", "cat cats dog", "go went see", "big bigger small", "father mother king", "cat cats rock"]

const Loaded = ({w}: {w: Weights}) => {
    const t = useTr()
    const vectors = useMemo(() => new Vectors(w), [w])
    const [mode, setMode] = useState<"neighbors" | "analogy">("neighbors")
    const [word, setWord] = useState("dog")
    const [question, setQuestion] = useState(QUESTIONS[0])
    const [exclude, setExclude] = useState(true)
    const asked = mode === "neighbors" ? [word] : question.trim().split(/\s+/)
    const found = asked.map((x) => vectors.find(x))
    const missing = asked.filter((_, i) => found[i] < 0 && asked[i])
    const ready = found.every((i) => i >= 0) && found.length === (mode === "neighbors" ? 1 : 3)
    const id = ready ? found.join(" ") : ""

    const answers = useMemo((): Array<[number, number]> => {
        if (!id) return []
        const ids = id.split(" ").map(Number)
        return ids.length === 1
            ? vectors.nearest(vectors.rows[ids[0]], 8, ids)
            : vectors.nearest(vectors.analogy(ids[0], ids[1], ids[2]), 5, exclude ? ids : [])
    }, [vectors, id, exclude])
    const picture = useMemo((): EmbeddingPicture => {
        const ids = id ? id.split(" ").map(Number) : []
        if (ids.length < 3) {
            return {vectors, star: true, arrows: [], marks: [...ids.map((i) => ({word: i, color: COLORS.query})), ...answers.map(([i]) => ({word: i, color: COLORS.near}))]}
        }
        const p = (i: number) => vectors.points[i]
        const end = p(ids[2]).map((v, k) => v + p(ids[1])[k] - p(ids[0])[k])
        const given = [...new Set(ids)].map((i) => ({word: i, color: COLORS.near}))
        const best = answers[0][0]
        return {
            vectors, star: false, arrows: [[p(ids[0]), p(ids[1]), COLORS.near], [p(ids[2]), end, COLORS.answer]],
            marks: ids.includes(best) ? given : [{word: best, color: COLORS.answer}, ...given],
        }
    }, [vectors, id, answers])
    const choose = useCallback((i: number) => {
        setMode("neighbors")
        setWord(vectors.names[i])
    }, [vectors])
    const largest = answers.length ? answers[0][1] : 1
    return (
        <>
            <div className="row">
                <button className={mode === "neighbors" ? "chip on" : "chip"} onClick={() => setMode("neighbors")}>{t("nearest neighbors", "nearest neighbor")}</button>
                <button className={mode === "analogy" ? "chip on" : "chip"} onClick={() => setMode("analogy")}>{t("analogy", "analogy")}</button>
            </div>
            <EmbeddingView picture={picture} onChoose={choose}/>
            {mode === "neighbors" ? <>
                <div className="row">
                    <input className="command" style={{maxWidth: 220}} value={word} maxLength={30} spellCheck={false} aria-label={t("Word", "단어")} onChange={(e) => setWord(e.target.value)}/>
                    {WORDS.map((x) => <button key={x} className={x === word ? "chip on" : "chip"} onClick={() => setWord(x)}>{x}</button>)}
                </div>
            </> : <>
                <div className="row">
                    <input className="command" style={{maxWidth: 280}} value={question} maxLength={60} spellCheck={false} aria-label={t("Three words a, b, c", "단어 세 개 a, b, c")} onChange={(e) => setQuestion(e.target.value)}/>
                    {QUESTIONS.map((x) => <button key={x} className={x === question ? "chip on" : "chip"} onClick={() => setQuestion(x)}>{x}</button>)}
                </div>
                <label className="row"><input type="checkbox" checked={exclude} onChange={(e) => setExclude(e.target.checked)}/>
                    {t("exclude the three given words from the answers", "주어진 세 단어를 답에서 제외")}</label>
            </>}
            <div className="formula" aria-live="polite">
                {ready ? <span>{mode === "neighbors" ? asked[0] : `${asked[1]} − ${asked[0]} + ${asked[2]}`}</span>
                    : <span role="status">{missing.length
                        ? t(`Not in the vocabulary: ${missing.join(", ")}`, `Vocabulary에 없는 단어: ${missing.join(", ")}`)
                        : t(mode === "neighbors" ? "Enter one word." : "Enter three words.", mode === "neighbors" ? "단어 하나를 입력한다." : "단어 세 개를 입력한다.")}</span>}
            </div>
            <div className="prob-list">{answers.map(([i, s]) => (
                <button key={i} className="prob pick" onClick={() => choose(i)}><code>{vectors.names[i]}</code>
                    <span><i style={{width: `${Math.max(0, 100 * s / Math.max(largest, 1e-9))}%`}}/></span>{s.toFixed(3)}</button>
            ))}</div>
            <p className="hint">{t(
                "Figure 2. The 2,000 word vectors, projected to the three directions of largest variance. The numbers are cosine similarities computed in all 64 dimensions. In the analogy mode the first arrow is the difference of the first two words and the second arrow is the same difference drawn from the third word. Selecting a point shows the neighbors of that word.",
                "그림 2. Word vector 2,000개를 분산이 가장 큰 세 방향으로 projection한 그림. 숫자는 64차원 전체에서 계산한 cosine similarity이다. Analogy에서 첫 화살표는 앞의 두 단어의 차이고, 둘째 화살표는 같은 차를 셋째 단어에서 시작하여 그린 것이다. 점을 선택하면 그 단어의 neighbor가 표시된다.")}</p>
        </>
    )
}

const EmbeddingLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("word_vectors")
    return (
        <section className="lab">
            {weights ? <Loaded w={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default EmbeddingLab
