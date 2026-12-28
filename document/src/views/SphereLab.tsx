import {useCallback, useMemo, useRef, useState} from "react"
import {alignment, embed, infoNce, uniformity} from "../engine/contrastive"
import {softmax, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import DigitPad from "../ui/DigitPad"
import {M} from "../ui/math"
import Range from "../ui/Range"
import {useFrames} from "../ui/useFrames"
import {useWeights} from "../ui/useWeights"
import {SAMPLES} from "./CnnLab"
import SphereView from "./SphereView"
import {CLASS_COLORS} from "./VaeView"

const PAUSE = 600                   // 자동 재생에서 한 장면이 머무는 시간(ms)
const NEAR = 10                     // 그린 숫자의 class를 정할 때 쓰는 이웃의 수

const dot = (a: Float64Array, b: Float64Array) => a.reduce((s, v, i) => s + v * b[i], 0)

const Loaded = ({w}: {w: Weights}) => {
    const t = useTr()
    const steps = w.about.frames as number[]
    const labels = w.about.labels as number[]
    const temperature = Number(w.about.temperature)
    const [method, setMethod] = useState(0)
    const [frame, setFrame] = useState(steps.length - 1)
    const [playing, setPlaying] = useState(false)
    const [picked, setPicked] = useState(0)
    const [image, setImage] = useState<number[] | null>(null)
    const since = useRef(0)
    useFrames(playing, () => {
        const now = performance.now()
        if (now - since.current < PAUSE) return
        since.current = now
        if (frame + 1 < steps.length) setFrame(frame + 1)
        else setPlaying(false)
    })
    // [장면][view][이미지]
    const run = useMemo(() => {
        const {shape: [frames, sides, n, d], data} = w.tensors[`z${method}`]
        return Array.from({length: frames}, (_, f) => Array.from({length: sides}, (_, v) => Array.from({length: n}, (_, i) =>
            Float64Array.from(data.subarray(((f * sides + v) * n + i) * d, ((f * sides + v) * n + i + 1) * d)))))
    }, [w, method])
    const curves = useMemo(() => ({align: run.map(([u, v]) => alignment(u, v)), uniform: run.map(([u]) => uniformity(u))}), [run])
    const [u, v] = run[frame]
    const loss = useMemo(() => infoNce(u, v, temperature).loss, [u, v, temperature])
    const share = useMemo(() => softmax(v.map((b) => dot(u[picked], b) / temperature)), [u, v, picked, temperature])
    const negative = share.reduce((top, p, j) => (j !== picked && (top < 0 || p > share[top]) ? j : top), -1)
    const last = frame === steps.length - 1
    const drawn = useMemo(() => (image && last && image.some((x) => x > 0) ? embed(w.tensors, `m${method}.`, image).z : null), [w, method, image, last])
    const votes = useMemo(() => {
        if (!drawn) return null
        const near = u.map((p, i) => [dot(p, drawn), labels[i]]).sort((a, b) => b[0] - a[0]).slice(0, NEAR)
        return labels.reduce((best, k) => (near.filter(([, l]) => l === k).length > near.filter(([, l]) => l === best).length ? k : best), near[0][1])
    }, [u, labels, drawn])
    const picture = useMemo(() => ({points: u, others: v, labels, picked, negative, drawn}), [u, v, labels, picked, negative, drawn])
    const onChoose = useCallback((i: number) => setPicked(i), [])
    const play = () => {
        // 마지막 장면에서 누르면 처음부터 다시 보인다.
        if (!playing && last) setFrame(0)
        since.current = performance.now()
        setPlaying(!playing)
    }
    const names: Record<string, string> = {
        "negatives": "InfoNCE", "alignment": t("alignment only", "alignment만 사용"),
        "stop-gradient": t("predictor, stop-gradient", "predictor, stop-gradient"), "no stop-gradient": t("predictor, no stop-gradient", "predictor, stop-gradient 없음"),
        "centering": t("centering, sharpening", "centering, sharpening"), "no centering": t("sharpening, no centering", "sharpening, centering 없음"),
    }
    return (
        <>
            <div className="row">
                <span>{t("objective", "목적함수")}</span>
                {(w.about.methods as string[]).map((name, i) => <button key={name} className={i === method ? "chip on" : "chip"} onClick={() => setMethod(i)}>{names[name]}</button>)}
            </div>
            <SphereView picture={picture} onChoose={onChoose}/>
            <div className="row">
                <button className="primary" onClick={play}>{playing ? t("Stop", "정지") : t("Play", "재생")}</button>
                <Range name={t("Training step", "학습 step")} value={frame} range={[0, steps.length - 1, 1]} onChange={(f) => {
                    setPlaying(false)
                    setFrame(f)
                }}>{t(`step ${steps[frame]}`, `step ${steps[frame]}`)}</Range>
                {CLASS_COLORS.map((color, k) => <span key={k}><i className="swatch" style={{background: color}}/>{k}</span>)}
            </div>
            <div className="formula" aria-live="polite">
                <M x={`\\mathcal{L}_{\\text{align}} = ${curves.align[frame].toFixed(3)}, \\quad \\mathcal{L}_{\\text{uniform}} = ${curves.uniform[frame].toFixed(3)}, \\quad \\mathcal{L}_{\\text{NCE}} = ${loss.toFixed(3)}, \\quad \\log N = ${Math.log(u.length).toFixed(3)}`}/>
                <M x={`p_{ii} = ${share[picked].toFixed(4)}, \\quad \\max_{j \\ne i} p_{ij} = ${share[negative].toFixed(4)}`}/>
                <small>{t(`Point i is a view of the digit ${labels[picked]}, and its hardest negative shows the digit ${labels[negative]}.`, `점 i는 숫자 ${labels[picked]}의 view이고, hardest negative는 숫자 ${labels[negative]}의 이미지이다.`)}</small>
            </div>
            <Chart x={steps} xLabel={t("training step", "학습 step")} yLabel="loss" range={[-2.2, 2.2]} cursor={steps[frame]} lines={[
                {name: "alignment", color: "#0ea5e9", values: curves.align}, {name: "uniformity", color: "#f59e0b", values: curves.uniform},
            ]}/>
            <details className="proof">
                <summary>{t("Embed a drawing", "직접 그린 숫자의 embedding")}</summary>
                <div className="bench">
                    <div>
                        <DigitPad image={image ?? SAMPLES[0]} onDraw={setImage}/>
                        <div className="row">
                            {SAMPLES.map((s, d) => <button key={d} className={s === image ? "chip on" : "chip"} onClick={() => setImage(s)}>{d}</button>)}
                        </div>
                    </div>
                    <p className="verdict" aria-live="polite">
                        {votes !== null ? <>{t(`most frequent label of the ${NEAR} nearest points`, `가장 가까운 점 ${NEAR}개에서 가장 많은 label`)} <strong>{votes}</strong></>
                            : last ? t("Draw or select a digit.", "숫자를 그리거나 선택한다.")
                                : t("The encoder of the last step is stored. Move the slider to the end.", "저장된 encoder는 마지막 step의 것이다. 슬라이더를 끝으로 옮기면 표시된다.")}
                    </p>
                </div>
            </details>
            <p className="hint">{t(
                `Figure 3. Embeddings of two views of ${u.length} test images during training without labels. The color is the digit, which the training never uses. A large and a small point connected by an arc are two views of one image. The three objectives with a missing component move all points to one place. Selecting a point shows its positive and its most similar negative.`,
                `그림 3. Label 없이 학습하는 동안 시험 이미지 ${u.length}개의 두 view에 대한 embedding. 색은 숫자를 나타내며 학습에는 쓰지 않는다. 호로 연결한 큰 점과 작은 점은 한 이미지의 두 view이다. 구성 요소가 하나 빠진 세 목적함수에서는 모든 점이 한곳에 모인다. 점을 선택하면 positive와 가장 비슷한 negative가 표시된다.`)}</p>
        </>
    )
}

const SphereLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("digits_ssl")
    return (
        <section className="lab">
            {weights ? <Loaded w={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default SphereLab
