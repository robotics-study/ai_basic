import {useCallback, useMemo, useState} from "react"
import {forward as classify} from "../engine/cnn"
import {Rng} from "../engine/rng"
import {assemble, forward, patches, permutePositions} from "../engine/vit"
import {softmax, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import DigitPad from "../ui/DigitPad"
import {M} from "../ui/math"
import {useWeights} from "../ui/useWeights"
import {SAMPLES} from "./CnnLab"
import VitView, {GRID, MapCell, SIDE} from "./VitView"

type Order = "original" | "patches" | "both"

const best = (p: ArrayLike<number>): number => {
    let top = 0
    for (let i = 1; i < p.length; i++) if (p[i] > p[top]) top = i
    return top
}

const Loaded = ({vit, cnn}: {vit: Weights; cnn: Weights}) => {
    const t = useTr()
    const [image, setImage] = useState(SAMPLES[2])
    const [order, setOrder] = useState<Order>("original")
    const [seed, setSeed] = useState(1)
    const [reader, setReader] = useState(0)
    const [chosen, setChosen] = useState<MapCell>({block: 0, head: 0, source: 1 + 2 * GRID + 1})
    const size = SIDE / GRID
    const permutation = useMemo(() => new Rng(seed).permutation(GRID * GRID), [seed])
    const moved = useMemo(() => {
        if (order === "original") return vit
        return order === "both" ? permutePositions(vit, permutation) : vit
    }, [vit, order, permutation])
    const seen = useMemo(() => {
        if (order === "original") return image
        const rows = patches(image, SIDE, size)
        return [...assemble(permutation.map((i) => rows[i]), SIDE, size)]
    }, [image, order, permutation, size])
    const {scores, weights} = useMemo(() => forward(moved, seen, SIDE), [moved, seen])
    const p = useMemo(() => softmax(scores), [scores])
    const other = useMemo(() => classify(cnn, seen).probs, [cnn, seen])
    const picture = useMemo(() => ({
        image: seen, weights, reader, cell: chosen,
        predictions: [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, 5).map((k) => ({char: String(k), probability: p[k]})),
    }), [seen, weights, reader, chosen, p])
    const onReader = useCallback((patch: number) => setReader(patch + 1), [])
    const value = weights[chosen.block][chosen.head][reader][chosen.source]
    const orders: Array<[Order, string]> = [
        ["original", t("original", "원래 순서")], ["patches", t("patches rearranged", "patch만 재배열")],
        ["both", t("patches and position embeddings rearranged", "patch와 position embedding을 함께 재배열")]]
    const verdict = (name: string, probs: ArrayLike<number>) => (
        <span>{name} <strong>{best(probs)}</strong> {(100 * probs[best(probs)]).toFixed(1)}%</span>
    )
    return (
        <>
            <VitView picture={picture} onReader={onReader} onCell={setChosen}/>
            <div className="row">
                <span>{t("attention read by", "attention을 읽는 token")}</span>
                <button className={reader === 0 ? "chip on" : "chip"} onClick={() => setReader(0)}>class token</button>
                {reader > 0 && <span>{t(`patch ${reader} (row ${Math.floor((reader - 1) / GRID) + 1}, column ${(reader - 1) % GRID + 1})`, `patch ${reader} (${Math.floor((reader - 1) / GRID) + 1}행 ${(reader - 1) % GRID + 1}열)`)}</span>}
            </div>
            <div className="formula" aria-live="polite">
                <M x={`a^{(${chosen.block + 1},${chosen.head + 1})}_{${reader},${chosen.source}} = ${value.toFixed(4)}, \\qquad \\tfrac{1}{${GRID * GRID + 1}} = ${(1 / (GRID * GRID + 1)).toFixed(4)}`}/>
                <small>{t(
                    `Weight with which token ${reader} reads token ${chosen.source} in block ${chosen.block + 1}, head ${chosen.head + 1}, and the weight if all tokens were read equally. Token 0 is the class token.`,
                    `Block ${chosen.block + 1}, head ${chosen.head + 1}에서 i = ${reader}인 token의 j = ${chosen.source}인 token에 대한 weight와, 모든 token을 균등하게 읽을 때의 weight. 번호 0은 class token이다.`)}</small>
            </div>
            <div className="bench">
                <div>
                    <DigitPad image={image} onDraw={setImage}/>
                    <div className="row">
                        {SAMPLES.map((s, d) => <button key={d} className={s === image ? "chip on" : "chip"} onClick={() => setImage(s)}>{d}</button>)}
                    </div>
                </div>
                <div>
                    <div className="row">
                        <span>{t("input", "입력")}</span>
                        {orders.map(([id, name]) => <button key={id} className={id === order ? "chip on" : "chip"} onClick={() => setOrder(id)}>{name}</button>)}
                        <button className="chip" disabled={order === "original"} onClick={() => setSeed(seed + 1)}>{t("another permutation", "다른 permutation")}</button>
                    </div>
                    <p className="verdict" aria-live="polite">
                        {image.some((v) => v > 0) ? <>{verdict("ViT", p)}<br/>{verdict("CNN", other)}</> : t("The input is empty.", "입력이 비어 있다.")}
                    </p>
                </div>
            </div>
            <p className="hint">{t(
                `Figure 1. The input is cut into ${GRID * GRID} patches of 4×4 pixels. Every square map shows the attention weights of one head for the selected reader, one cell per patch, and the small cell at its upper left is the weight of the class token. The brightest color is the largest weight of the map. Selecting a patch of the image makes it the reader, marked in red. Selecting a cell of a map displays its weight and connects it to its patch.`,
                `그림 1. 입력은 4×4 픽셀 patch ${GRID * GRID}개로 나뉜다. 정사각형 map 하나가 head 하나의 attention weight이며 칸 하나가 patch 하나에 해당한다. 왼쪽 위의 작은 칸은 class token에 대한 weight이다. 가장 밝은 색이 그 map의 최댓값이다. 이미지의 patch를 선택하면 그 patch가 attention을 읽는 token이 되고 빨간색으로 표시된다. Map의 칸을 선택하면 weight 값이 표시되고 해당 patch와 선으로 연결된다.`)}</p>
        </>
    )
}

const VitLab = () => {
    const t = useTr()
    const vit = useWeights("digits_vit")
    const cnn = useWeights("digits_cnn")
    return (
        <section className="lab">
            {vit.weights && cnn.weights ? <Loaded vit={vit.weights} cnn={cnn.weights}/>
                : <p className="notice">{vit.error ?? cnn.error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default VitLab
