import {useMemo, useState} from "react"
import {averagePrecision, boxAt, curve, decode, Detection, forward, iou, Located, match, meanAp, nms} from "../engine/detection"
import {SHAPES} from "../engine/scenes"
import {box, photograph} from "../engine/shapes"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import {M} from "../ui/math"
import Range from "../ui/Range"
import {useFrames} from "../ui/useFrames"
import {useWeights} from "../ui/useWeights"
import DetectionView, {KIND_COLORS, Location} from "./DetectionView"

type Shown = "candidates" | "nms" | "matching"

const LOWEST = 0.05             // 평가할 때 남겨 두는 가장 작은 확률. 아래 slider의 최솟값과 같다
const TOTAL = 100
const GRID = Array.from({length: 101}, (_, i) => i / 100)
const KIND_NAMES = SHAPES

const truthOf = (seed: number) => {
    const {scene, image} = photograph(seed)
    return {image, truth: scene.things.map((t): Detection => ({kind: t.kind, score: 1, box: box(t)}))}
}

interface Evaluated {
    found: Located[][]
    truth: Detection[][]
}

// 평가 이미지 전체의 precision-recall curve와 AP
const Evaluation = ({weights, score, overlap}: {weights: Weights; score: number; overlap: number}) => {
    const t = useTr()
    const [running, setRunning] = useState(false)
    const [threshold, setThreshold] = useState(0.5)
    const [{found, truth}, setDone] = useState<Evaluated>({found: [], truth: []})
    const finished = found.length >= TOTAL
    useFrames(running && !finished, () => {
        const {image, truth: objects} = truthOf(found.length + 1)
        setDone({found: [...found, decode(forward(weights, image), LOWEST)], truth: [...truth, objects]})
    })
    const kept = useMemo(() => (finished ? found.map((ds) => nms(ds.filter((d) => d.score >= score), overlap)) : []), [finished, found, score, overlap])
    const lines = useMemo(() => KIND_NAMES.map((name, k) => {
        const c = curve(kept, finished ? truth : [], k, threshold)
        const best = [...c.precision]
        for (let i = best.length - 2; i >= 0; i--) best[i] = Math.max(best[i], best[i + 1])
        return {
            name: `${name}, AP ${averagePrecision(c).toFixed(3)}`, color: KIND_COLORS[k],
            values: GRID.map((r) => best[c.recall.findIndex((v) => v >= r)] ?? NaN),
        }
    }), [kept, truth, finished, threshold])
    return (
        <>
            <div className="row">
                <button className="primary" disabled={finished} onClick={() => setRunning(!running)}>
                    {finished ? t(`${TOTAL} images evaluated`, `이미지 ${TOTAL}장 평가 완료`) : running ? t(`Pause (${found.length}/${TOTAL})`, `일시정지 (${found.length}/${TOTAL})`) : t(`Evaluate ${TOTAL} images`, `이미지 ${TOTAL}장 평가`)}
                </button>
                <Range name={t("IoU required for a true positive", "true positive로 인정하는 IoU")} value={threshold} range={[0.5, 0.95, 0.05]} onChange={setThreshold}>
                    {t("true positive if", "true positive 기준")} <M x={`\\mathrm{IoU} \\ge ${threshold.toFixed(2)}`}/>
                </Range>
                {finished && <strong>mAP {meanAp(kept, truth, threshold).toFixed(3)}</strong>}
            </div>
            {finished && <Chart x={GRID} lines={lines} range={[0, 1]} xLabel="recall" yLabel="interpolated precision"/>}
        </>
    )
}

const Loaded = ({weights}: {weights: Weights}) => {
    const t = useTr()
    const [seed, setSeed] = useState(1)
    const [score, setScore] = useState(0.3)
    const [overlap, setOverlap] = useState(0.6)
    const [shown, setShown] = useState<Shown>("nms")
    const [truthShown, setTruthShown] = useState(false)
    const [chosen, setChosen] = useState<Location | null>(null)
    const {image, truth} = useMemo(() => truthOf(seed), [seed])
    const trace = useMemo(() => forward(weights, image), [weights, image])
    const candidates = useMemo(() => decode(trace, score), [trace, score])
    const kept = useMemo(() => nms(candidates, overlap), [candidates, overlap])
    // 확률이 매우 작은 위치도 후보에 넣어야 모든 물체에 예측이 하나씩 배정된다.
    const matched = useMemo(() => {
        const all = decode(trace, 0)
        return match(all, truth).map((i) => all[i])
    }, [trace, truth])
    const picked = useMemo((): Location => {
        if (chosen) return chosen
        const n = trace.p.size
        const i = trace.p.data.indexOf(trace.p.data.reduce((a, v) => Math.max(a, v), 0))
        return {kind: Math.floor(i / n / n), row: Math.floor(i / n) % n, col: i % n}
    }, [chosen, trace])
    const own = useMemo(() => boxAt(trace, picked.row, picked.col), [trace, picked])
    const boxes: Located[] = shown === "candidates" ? candidates : shown === "nms" ? kept : matched
    const picture = useMemo(() => ({
        image, trace, own, picked, truth: truthShown ? truth.map((o) => o.box) : [],
        boxes: boxes.map((d) => ({box: d.box, color: KIND_COLORS[d.kind]})),
    }), [image, trace, own, picked, truth, truthShown, boxes])

    const n = trace.p.size
    const cell = picked.row * n + picked.col
    const p = trace.p.data[picked.kind * n * n + cell]
    const [l, up, r, down] = [0, 1, 2, 3].map((m) => trace.d.data[m * n * n + cell].toFixed(1))
    const best = truth.reduce((a, o) => Math.max(a, iou(own, o.box)), 0)
    const isIt = (d: Located) => d.kind === picked.kind && d.row === picked.row && d.col === picked.col
    const winner = kept.find((d) => d.kind === picked.kind && d.score >= p && iou(d.box, own) > overlap)
    const state = p < score ? t("The probability is below the score threshold.", "확률이 score threshold보다 작다.")
        : kept.some(isIt) ? t("The box is kept by non-maximum suppression.", "Non-maximum suppression에서 유지된다.")
            : winner ? t(`The box is suppressed by a box with p = ${winner.score.toFixed(3)} and IoU ${iou(winner.box, own).toFixed(2)}.`, `p = ${winner.score.toFixed(3)}이고 IoU가 ${iou(winner.box, own).toFixed(2)}인 box에 의해 제거된다.`) : ""
    const go = (step: number) => {
        setSeed(Math.max(1, seed + step))
        setChosen(null)
    }
    const views: Array<[Shown, string]> = [
        ["candidates", t(`above the threshold (${candidates.length})`, `threshold 이상 (${candidates.length})`)],
        ["nms", t(`after NMS (${kept.length})`, `NMS 이후 (${kept.length})`)],
        ["matching", t(`one-to-one matching (${matched.length})`, `일대일 matching (${matched.length})`)],
    ]
    return (
        <>
            <div className="row">
                <button className="chip" disabled={seed === 1} onClick={() => go(-1)}>{t("Previous image", "이전 이미지")}</button>
                <button className="primary" onClick={() => go(1)}>{t("Next image", "다음 이미지")}</button>
                <span>{t(`image ${seed}, ${truth.length} objects`, `이미지 ${seed}, 물체 ${truth.length}개`)}</span>
            </div>
            <DetectionView picture={picture} onPick={setChosen}/>
            <div className="row">
                <span>{t("boxes", "box")}</span>
                {views.map(([id, name]) => <button key={id} className={id === shown ? "chip on" : "chip"} onClick={() => setShown(id)}>{name}</button>)}
                <button className={truthShown ? "chip on" : "chip"} aria-pressed={truthShown} onClick={() => setTruthShown(!truthShown)}>{t("true boxes (white)", "정답 box(흰색)")}</button>
            </div>
            <div className="row">
                <Range name="score threshold" value={score} range={[LOWEST, 0.95, 0.05]} onChange={setScore}>score threshold {score.toFixed(2)}</Range>
                <Range name="NMS threshold" value={overlap} range={[0, 1, 0.05]} onChange={setOverlap}>NMS threshold {overlap.toFixed(2)}</Range>
            </div>
            <div className="formula" aria-live="polite">
                <M x={`p(\\text{${KIND_NAMES[picked.kind]}} \\mid ${picked.row}, ${picked.col}) = ${p.toFixed(3)}, \\quad (l, t, r, b) = (${l}, ${up}, ${r}, ${down})`}/>
                <M x={`\\text{box} = (${own.map((v) => v.toFixed(1)).join(", ")}), \\quad \\max \\mathrm{IoU} = ${best.toFixed(2)}`}/>
                <small>{state}</small>
            </div>
            <Evaluation weights={weights} score={score} overlap={overlap}/>
            <p className="hint">{t(
                "Figure 1. The detector on a rendered 64×64 image. The four planes in the middle hold the probability of each class at the 16×16 locations, on a square root scale. Selecting a location there marks its cell and the receptive field of 51×51 pixels in the image, and its box with the four distances in the output. Boxes carry the color of their class. Below, the precision-recall curves of 100 images follow the thresholds.",
                "그림 1. 렌더링한 64×64 이미지에 적용한 detector. 가운데의 판 네 개는 16×16개 위치에서의 class별 확률을 제곱근 척도로 나타낸다. 이 판에서 위치를 선택하면 이미지에 해당 칸과 51×51 픽셀의 receptive field가, 출력에 box와 네 거리가 표시된다. Box의 색은 class를 나타낸다. 아래의 precision-recall curve는 이미지 100장에 대한 것이며 threshold에 따라 다시 계산된다.")}</p>
        </>
    )
}

const DetectionLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("shapes_detector")
    return (
        <section className="lab">
            {weights ? <Loaded weights={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default DetectionLab
