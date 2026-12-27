import {useMemo, useState} from "react"
import {embedImage, embedText, read, see} from "../engine/clip"
import {caption, questions, render, SceneObject} from "../engine/scenes"
import {answer, forward, imageTokens} from "../engine/vlm"
import {softmax, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {useWeights} from "../ui/useWeights"
import ClipView, {ClipData} from "./ClipView"
import SceneEditor, {START} from "./SceneEditor"
import VlmView, {PATCHES, VlmData} from "./VlmView"

// 같은 단어를 다르게 조합한 caption들. 두 물체 이상일 때만 만들 수 있다.
export const candidates = (scene: SceneObject[]): Array<[string, string[]]> => {
    const out: Array<[string, string[]]> = [["true caption", caption(scene)]]
    if (scene.length >= 2) {
        const [a, b, ...rest] = scene
        const swap = (x: SceneObject, y: SceneObject, key: "color" | "shape") => [{...x, [key]: y[key]}, {...y, [key]: x[key]}, ...rest]
        out.push(["colors swapped", caption(swap(a, b, "color"))], ["shapes swapped", caption(swap(a, b, "shape"))],
            ["cells swapped", caption([{...a, cell: b.cell}, {...b, cell: a.cell}, ...rest])])
    }
    out.push(["one object removed", caption(scene.length > 1 ? scene.slice(1) : [{...scene[0], cell: (scene[0].cell + 1) % 4}])])
    // 같은 caption이 둘 생기면(같은 색끼리 바꾼 경우) 하나만 남긴다.
    return out.filter(([, c], i) => out.findIndex(([, d]) => d.join(" ") === c.join(" ")) === i)
}

const ClipPart = ({w, image, scene}: {w: Weights; image: Float64Array; scene: SceneObject[]}) => {
    const t = useTr()
    const [chosen, setChosen] = useState(0)
    const list = useMemo(() => candidates(scene), [scene])
    const seen = useMemo(() => see(w, image), [w, image])
    const imageEmbedding = useMemo(() => embedImage(w, seen), [w, seen])
    const scale = Math.exp(w.tensors.scale.data[0])
    const scores = useMemo(() => list.map(([, c]) => scale * embedText(w, c).reduce((s, v, i) => s + v * imageEmbedding[i], 0)), [list, w, scale, imageEmbedding])
    const probs = useMemo(() => softmax(Float64Array.from(scores)), [scores])
    const pick = Math.min(chosen, list.length - 1)
    const data = useMemo((): ClipData => {
        const vocabulary = w.about.vocabulary as string[]
        const words = [...list[pick][1], "<end>"]
        const {stream} = read(w, words.map((x) => vocabulary.indexOf(x)))
        const last = seen.weights[seen.weights.length - 1]
        return {
            image, vision: seen.stream[seen.stream.length - 1], imageEmbedding, words, text: stream[stream.length - 1],
            textEmbedding: embedText(w, list[pick][1]),
            attention: Float64Array.from({length: PATCHES}, (_, j) => last.reduce((s, head) => s + head[0][j + 1], 0) / last.length),
            scores: list.map((_, i) => ({char: String.fromCharCode(65 + i), probability: probs[i]})),
        }
    }, [w, image, seen, imageEmbedding, list, pick, probs])
    return (
        <>
            <ClipView data={data}/>
            <p className="hint">{t(
                "Figure 1. CLIP. The image encoder (top) and the text encoder (bottom) each produce a unit vector. The bars on the right are the softmax of the scaled cosine similarities over the candidate captions below. The heat map over the image is the weight with which the class token attends to each patch in the last block, averaged over heads.",
                "그림 1. CLIP. 위 줄의 image encoder와 아래 줄의 text encoder가 각각 단위 벡터를 출력한다. 오른쪽 막대는 아래 후보 caption에 대한 scale된 cosine similarity의 softmax이다. 그림 위의 색은 마지막 block에서 class token이 각 patch를 참조하는 weight를 head에 대해 평균한 것이다.")}</p>
            <div className="prob-list wide">
                {list.map(([name, words], i) => (
                    <button key={name} className={i === pick ? "prob pick on" : "prob pick"} onClick={() => setChosen(i)}>
                        <code>{String.fromCharCode(65 + i)}</code><span className="caption"><small>{t(name, ({
                            "true caption": "정답 caption", "colors swapped": "색 교환", "shapes swapped": "도형 교환",
                            "cells swapped": "칸 교환", "one object removed": "물체 하나 제거",
                        } as Record<string, string>)[name])}</small> {words.join(" ")}</span>
                        <span><i style={{width: `${100 * probs[i]}%`}}/></span>{(100 * probs[i]).toFixed(1)}%</button>
                ))}
            </div>
        </>
    )
}

const VlmPart = ({vision, w, image, scene}: {vision: Weights; w: Weights; image: Float64Array; scene: SceneObject[]}) => {
    const t = useTr()
    const asks = useMemo(() => questions(scene), [scene])
    const [ask, setAsk] = useState(0)
    const [block, setBlock] = useState(2)
    const [head, setHead] = useState<number | null>(null)
    const [reader, setReader] = useState<number | null>(null)
    const q = Math.min(ask, asks.length - 1)
    const [question, want] = asks[q]
    const seen = useMemo(() => see(vision, image), [vision, image])
    const tokens = useMemo(() => imageTokens(vision, w, image), [vision, w, image])
    const ids = useMemo(() => answer(w, tokens, question), [w, tokens, question])
    const result = useMemo(() => forward(w, tokens, ids), [w, tokens, ids])
    const vocabulary = w.about.vocabulary as string[]
    const names = ids.map((i) => vocabulary[i])
    const start = question.length + 1
    const words = names.slice(start)
    const n = PATCHES + ids.length
    const at = Math.min(reader ?? PATCHES + start - 1, n - 1)
    const heads = result.weights[block]
    const weights = useMemo(() => Array.from({length: n}, (_, i) => head === null
        ? heads[0][i].map((_, j) => heads.reduce((s, h) => s + h[i][j], 0) / heads.length)
        : heads[head][i]), [heads, head, n])
    const data = useMemo((): VlmData => {
        const probs = softmax(result.scores[at])
        const ranked = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 6)
        return {
            image, features: seen.stream[seen.stream.length - 1].slice(1), tokens, names: ids.map((i) => vocabulary[i]),
            stream: result.stream[block + 1], weights, reader: at,
            predictions: ranked.map((i) => ({char: vocabulary[i], probability: probs[i]})),
        }
    }, [image, seen, tokens, ids, vocabulary, result, block, weights, at])
    const right = words.join(" ") === want.join(" ")
    return (
        <>
            <div className="row">
                {[0, 1, 2].map((i) => <button key={i} className={i === block ? "chip on" : "chip"} onClick={() => setBlock(i)}>block {i + 1}</button>)}
                <span>·</span>
                <button className={head === null ? "chip on" : "chip"} onClick={() => setHead(null)}>{t("mean of heads", "head 평균")}</button>
                {[0, 1, 2, 3].map((i) => <button key={i} className={i === head ? "chip on" : "chip"} onClick={() => setHead(i)}>head {i + 1}</button>)}
            </div>
            <VlmView data={data}/>
            <p className="hint">{t(
                "Figure 2. Vision-language model. The patch rows of the frozen CLIP image encoder pass through a two-layer projector and become the first 16 positions of the decoder. The question, ? and the generated answer follow. The heat map over the image is the weight with which the selected position attends to the 16 image tokens.",
                "그림 2. Vision-language model. Frozen CLIP image encoder의 patch 행이 two-layer projector를 지나 decoder의 처음 16개 위치가 된다. 그 뒤에 질문, ?, 생성한 답이 이어진다. 그림 위의 색은 선택한 위치가 image token 16개를 참조하는 weight이다.")}</p>
            <div className="row questions">
                {asks.map(([words], i) => (
                    <button key={i} className={i === q ? "chip on" : "chip"} onClick={() => {
                        setAsk(i)
                        setReader(null)
                    }}>{words.join(" ")}</button>
                ))}
            </div>
            <div className="tokens">
                {names.map((x, i) => (
                    <button key={i} className={PATCHES + i === at ? "on" : undefined} onClick={() => setReader(PATCHES + i)}
                            style={i >= start ? {fontWeight: 700} : undefined}>{x}</button>
                ))}
            </div>
            <p className="hint">{t(
                `Answer: “${words.join(" ")}” (${right ? "correct" : `expected “${want.join(" ")}”`}). Select a word to see which patches it attends to and what the model predicts after it.`,
                `답: “${words.join(" ")}” (${right ? "정답" : `정답은 “${want.join(" ")}”`}). 단어를 선택하면 그 위치가 참조하는 patch와 다음 단어의 예측이 표시된다.`)}</p>
        </>
    )
}

const VlmLab = ({part}: {part: "clip" | "vlm"}) => {
    const t = useTr()
    const vision = useWeights("scenes_clip")
    const decoder = useWeights("scenes_vlm")
    const [scene, setScene] = useState<SceneObject[]>(START)
    const [cell, setCell] = useState(0)
    const image = useMemo(() => render(scene), [scene])
    const v = vision.weights
    const d = decoder.weights
    const waiting = <p className="notice">{vision.error ?? decoder.error ?? t("Loading the weights…", "weight를 받는 중…")}</p>
    return (
        <section className="lab">
            <SceneEditor scene={scene} cell={cell} onCell={setCell} onChange={setScene}/>
            {!v ? waiting : part === "clip" ? <ClipPart w={v} image={image} scene={scene}/>
                : d ? <VlmPart vision={v} w={d} image={image} scene={scene}/> : waiting}
        </section>
    )
}

export default VlmLab
