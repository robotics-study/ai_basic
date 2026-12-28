import {useMemo, useState} from "react"
import {SHAPES} from "../engine/scenes"
import {classIou, confusion, forward, labels, probabilities, prompted} from "../engine/segmentation"
import {classes, owners, photograph, SIZE} from "../engine/shapes"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {M} from "../ui/math"
import {useWeights} from "../ui/useWeights"
import {KIND_COLORS} from "./DetectionView"
import SegmentationView from "./SegmentationView"

type Model = "skip" | "plain" | "prompt"
type Shown = "prediction" | "truth" | "errors"

const NAMES = ["table", ...SHAPES]
const CLASSES = NAMES.length
const TABLE: [number, number, number] = [0.12, 0.16, 0.27]
const PAINT = [TABLE, ...KIND_COLORS.map((c): [number, number, number] => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16) / 255) as [number, number, number])]
const WRONG: [number, number, number] = [0.96, 0.25, 0.37]
const MASK: [number, number, number] = [0.13, 0.83, 0.93]

const draw = (color: (pixel: number) => readonly number[]): Float64Array => {
    const n = SIZE * SIZE
    const out = new Float64Array(3 * n)
    for (let i = 0; i < n; i++) color(i).forEach((v, c) => { out[c * n + i] = v })
    return out
}

const Loaded = ({nets}: {nets: Record<Model, Weights>}) => {
    const t = useTr()
    const [seed, setSeed] = useState(1)
    const [model, setModel] = useState<Model>("skip")
    const [shown, setShown] = useState<Shown>("prediction")
    const [chosen, setChosen] = useState<{row: number; col: number} | null>(null)
    const {scene, image} = useMemo(() => photograph(seed), [seed])
    const own = useMemo(() => owners(scene), [scene])
    const truth = useMemo(() => classes(scene), [scene])
    // 처음에는 마지막에 놓여 가려지지 않은 물체의 중심을 고른다.
    const last = scene.things[scene.things.length - 1]
    const picked = useMemo(() => chosen ?? {row: last.y, col: last.x}, [chosen, last])
    const pixel = picked.row * SIZE + picked.col
    // Prompt를 쓰지 않는 모델은 픽셀을 바꾸어도 다시 계산하지 않는다.
    const point = model === "prompt" ? picked : null
    const input = useMemo(() => (point ? prompted(image, point.row, point.col) : image), [image, point])
    const trace = useMemo(() => forward(nets[model], input), [nets, model, input])
    const target = useMemo(() => {
        if (!point) return truth
        const chosenThing = own[point.row * SIZE + point.col]
        return own.map((i) => Number(i >= 0 && i === chosenThing))
    }, [own, truth, point])
    const predicted = useMemo(() => (point ? Int32Array.from(trace.out.data, (v) => Number(v > 0)) : labels(trace.out)), [point, trace])
    const output = useMemo(() => {
        const paint = (values: Int32Array) => (i: number) => (model === "prompt" ? (values[i] ? MASK : TABLE) : PAINT[values[i]])
        if (shown === "errors") return draw((i) => (predicted[i] === target[i] ? TABLE : WRONG))
        return draw(paint(shown === "truth" ? target : predicted))
    }, [model, shown, predicted, target])
    const picture = useMemo(() => ({image, trace, output, skip: model !== "plain", picked}), [image, trace, output, model, picked])

    const kinds = model === "prompt" ? 2 : CLASSES
    const ious = classIou(confusion(target, predicted, kinds), kinds)
    const present = ious.filter(Number.isFinite)
    const wrong = predicted.reduce((n, v, i) => n + Number(v !== target[i]), 0)
    const p = model === "prompt" ? [] : [...probabilities(trace.out, pixel)]
    const onTable = own[pixel] < 0
    const go = (step: number) => {
        setSeed(Math.max(1, seed + step))
        setChosen(null)
    }
    const models: Array<[Model, string]> = [["skip", "U-Net"], ["plain", t("without skip connections", "skip connection 없음")], ["prompt", t("with a point prompt", "point prompt 사용")]]
    const views: Array<[Shown, string]> = [["prediction", t("prediction", "예측")], ["truth", t("ground truth", "정답")], ["errors", t(`wrong pixels (${wrong})`, `틀린 픽셀 (${wrong})`)]]
    return (
        <>
            <div className="row">
                <button className="chip" disabled={seed === 1} onClick={() => go(-1)}>{t("Previous image", "이전 이미지")}</button>
                <button className="primary" onClick={() => go(1)}>{t("Next image", "다음 이미지")}</button>
                <span>{t(`image ${seed}, ${scene.things.length} objects`, `이미지 ${seed}, 물체 ${scene.things.length}개`)}</span>
            </div>
            <div className="row">
                <span>{t("network", "신경망")}</span>
                {models.map(([id, name]) => <button key={id} className={id === model ? "chip on" : "chip"} onClick={() => setModel(id)}>{name}</button>)}
            </div>
            <SegmentationView picture={picture} onPick={setChosen}/>
            <div className="row">
                <span>{t("output", "출력")}</span>
                {views.map(([id, name]) => <button key={id} className={id === shown ? "chip on" : "chip"} onClick={() => setShown(id)}>{name}</button>)}
                {model !== "prompt" && NAMES.map((name, k) => (
                    <span key={name}><i className="swatch" style={{background: `rgb(${PAINT[k].map((v) => Math.round(255 * v)).join(" ")})`}}/>{name}</span>
                ))}
            </div>
            <div className="formula" aria-live="polite">
                {model === "prompt"
                    ? <M x={`p(\\text{mask} \\mid ${picked.row}, ${picked.col}) = ${(1 / (1 + Math.exp(-trace.out.data[pixel]))).toFixed(3)}, \\quad \\mathrm{IoU} = ${Number.isFinite(ious[1]) ? ious[1].toFixed(3) : "-"}`}/>
                    : <>
                        <M x={`p(\\cdot \\mid ${picked.row}, ${picked.col}) = (${p.map((v) => v.toFixed(3)).join(",\\, ")})`}/>
                        <M x={`\\mathrm{mIoU} = ${(present.reduce((a, v) => a + v, 0) / present.length).toFixed(3)}`}/>
                    </>}
                <small>{model === "prompt"
                    ? onTable ? t("The selected pixel belongs to the table, and the network was trained only with prompts on objects.", "선택한 픽셀은 물체가 아니라 table에 있다. 신경망은 물체 위의 prompt로만 학습했다.")
                        : t("The mask of the object at the selected pixel. Its class is not predicted.", "선택한 픽셀에 있는 물체의 mask. Class는 예측하지 않는다.")
                    : t(`The probabilities are in the order ${NAMES.join(", ")}. The mIoU is the mean over the classes present in this image or its prediction.`, `확률의 순서는 ${NAMES.join(", ")}이다. mIoU는 이 이미지나 예측에 있는 class에 대한 평균이다.`)}</small>
            </div>
            <p className="hint">{t(
                "Figure 1. The U-Net on a rendered 64×64 image, with the encoder on the left and the decoder on the right. Every plane shows all maps of one stage, labeled by their number and size. The green arrows are the skip connections. Selecting a pixel of the image or of the output displays its probabilities, and with a point prompt it chooses the object.",
                "그림 1. 렌더링한 64×64 이미지에 적용한 U-Net. 왼쪽이 encoder, 오른쪽이 decoder이다. 판 하나가 한 단계의 모든 map을 나타내며, 위에 map의 수와 크기를 적었다. 초록색 화살표는 skip connection이다. 이미지나 출력의 픽셀을 선택하면 그 픽셀의 확률이 표시되고, point prompt를 사용하는 신경망에서는 물체가 선택된다.")}</p>
        </>
    )
}

const SegmentationLab = () => {
    const t = useTr()
    const skip = useWeights("shapes_unet_skip")
    const plain = useWeights("shapes_unet_plain")
    const prompt = useWeights("shapes_unet_prompt")
    const nets = useMemo(() => (skip.weights && plain.weights && prompt.weights ? {skip: skip.weights, plain: plain.weights, prompt: prompt.weights} : null), [skip.weights, plain.weights, prompt.weights])
    return (
        <section className="lab">
            {nets ? <Loaded nets={nets}/>
                : <p className="notice">{skip.error ?? plain.error ?? prompt.error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default SegmentationLab
