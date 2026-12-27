import {useCallback, useMemo, useState} from "react"
import {Position, run} from "../engine/transformer"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {M} from "../ui/math"
import {visible} from "../ui/tiles"
import {usePrefix} from "../ui/usePrefix"
import {useWeights} from "../ui/useWeights"
import TransformerView, {BlockData, HEADS, WINDOW} from "./TransformerView"
import {Reading, topPredictions, useWriter, Writer} from "./Writer"

const Loaded = ({w}: {w: Weights}) => {
    const t = useTr()
    const writer = useWriter(String(w.about.alphabet), Number(w.about.context))
    const {text, tokens, now, temperature} = writer
    const {setChosen} = writer
    const positions = usePrefix(tokens, (x, known: Position[]) => run(w, x, known))
    const depth = positions[0].blocks.length
    const [block, setBlock] = useState(0)
    const [head, setHead] = useState(0)
    // 선택한 위치에서 몇 글자 앞을 보는가. null이면 weight가 가장 큰 글자를 고른다.
    const [picked, setPicked] = useState<number | null>(null)

    const from = Math.max(0, now - WINDOW + 1)
    const data = useMemo((): BlockData => {
        const shown = positions.slice(from, now + 1)
        const traces = shown.map((p) => p.blocks[block])
        return {
            chars: [...text].slice(from, now + 1),
            into: traces.map((x) => x.into), mixed: traces.map((x) => x.mixed), out: traces.map((x) => x.out),
            weights: Array.from({length: HEADS}, (_, h) => traces.map((x) => x.weights[h].subarray(from))),
            hidden: traces[traces.length - 1].hidden,
            predictions: block === depth - 1 ? topPredictions(positions[now].scores, writer, 9) : null,
        }
        // writer에서 예측에 쓰는 것은 temperature뿐이다.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [positions, text, from, now, block, depth, temperature])
    const {logits, weights} = positions[now].blocks[block]
    const share = weights[head]
    const inside = share.subarray(from)
    const source = Math.min(picked ?? inside.indexOf(Math.max(...inside)), now - from)
    const entry = useMemo(() => ({head, source}), [head, source])
    const pick = useCallback((h: number, reader: number, column: number) => {
        setHead(h)
        if (column > reader || from + reader > now) return
        // 다른 줄을 고르면 그 글자가 새 창의 끝이 된다.
        const at = from + reader
        setChosen(at)
        setPicked(from + column - Math.max(0, at - WINDOW + 1))
    }, [from, now, setChosen])
    const j = from + source
    const quoted = (i: number) => `“${visible(text[i])}”`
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
            <TransformerView data={data} entry={entry} onPick={pick}/>
            <div className="formula">
                <small>{t(`block ${block + 1}, head ${head + 1}: position ${now + 1} ${quoted(now)} reads position ${j + 1} ${quoted(j)}`,
                    `block ${block + 1}, head ${head + 1}: 위치 ${now + 1} ${quoted(now)}가 위치 ${j + 1} ${quoted(j)}를 참조`)}</small>
                <M x={`e_{${now + 1},${j + 1}} = \\frac{q_{${now + 1}}^{\\top} k_{${j + 1}}}{\\sqrt{d_h}} = ${logits[head][j].toFixed(2)}, \\quad \\alpha_{${now + 1},${j + 1}} = \\frac{\\exp e_{${now + 1},${j + 1}}}{\\sum_{i \\le ${now + 1}} \\exp e_{${now + 1},i}} = ${share[j].toFixed(3)}`}/>
            </div>
            <Reading writer={writer} shade={share}/>
            <p className="hint">{t(
                "Figure 1. One transformer block. Each row of a plane is a character position, and the last 16 positions are drawn with the first 32 of 96 components. In a head, row i and column j give the weight with which position i reads position j; dark is 0 and yellow is 1. The upper triangle is zero because of the causal mask. The feed-forward plane shows the 384 hidden units at the selected position. Orange pipes are residual connections. The shading of the text above shows the weights of the selected head over the entire input.",
                "그림 1. Transformer block 하나. 판의 한 행은 글자 위치 하나이며, 마지막 16개 위치에 대해 96개 성분 중 처음 32개를 나타낸다. Head에서 i행 j열은 위치 i가 위치 j를 참조하는 weight이고, 어두운 색은 0, 노란색은 1이다. Causal mask 때문에 위쪽 삼각형은 0이다. Feed-forward 판은 선택한 위치의 hidden unit 384개이다. 주황색 관은 residual connection이다. 위 글의 음영은 선택한 head가 입력 전체에 부여한 weight이다.")}</p>
            <Writer writer={writer} scores={positions[positions.length - 1].scores}>
                <p className="hint">{t("Weights of all heads at the selected position, by distance", "선택한 위치에서 거리에 따른 각 head의 weight")}</p>
                <HeadBars weights={weights} head={head}/>
            </Writer>
        </>
    )
}

const REACH = 24

// 가로축은 거리(0이 자기 자신), 줄 하나가 head 하나.
const HeadBars = ({weights, head}: {weights: Float64Array[]; head: number}) => {
    const t = useTr()
    return (
        <figure className="chart">
            <svg viewBox="0 0 620 230" role="img" aria-label={t("Attention weight by distance", "거리에 따른 attention weight")}>
                {weights.map((w, h) => (
                    <g key={h} transform={`translate(56 ${10 + h * 46})`}>
                        <text x={-8} y={26} textAnchor="end">head {h + 1}</text>
                        <line x1={0} x2={552} y1={38} y2={38} className="grid"/>
                        {Array.from({length: Math.min(REACH, w.length)}, (_, d) => {
                            const tall = 36 * w[w.length - 1 - d]
                            return <rect key={d} x={d * 23 + 2} y={38 - tall} width={18} height={tall} fill={h === head ? "#eab308" : "#6366f1"}/>
                        })}
                    </g>
                ))}
                {[0, 5, 10, 15, 20].map((d) => <text key={d} x={56 + d * 23 + 11} y={208} textAnchor="middle">{d}</text>)}
                <text x={330} y={226} textAnchor="middle">{t("distance (characters)", "거리(글자 수)")}</text>
            </svg>
        </figure>
    )
}

const TransformerLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("story_transformer")
    return (
        <section className="lab">
            {weights ? <Loaded w={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default TransformerLab
