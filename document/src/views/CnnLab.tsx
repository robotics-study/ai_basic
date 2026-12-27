import {useMemo, useState} from "react"
import digits from "../data/digits.json"
import {at, CnnTrace, forward} from "../engine/cnn"
import {Tensor, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import DigitPad from "../ui/DigitPad"
import {css, heat, signed} from "../ui/tiles"
import {useWeights} from "../ui/useWeights"
import CnnView, {Unit} from "./CnnView"

export const SAMPLES = digits.map((d) => d.map((v) => v / 255))

const Grid = ({values, color}: {values: number[]; color: (v: number) => string}) => (
    <div className="grid3">
        {values.map((v, i) => <span key={i} style={{background: color(v)}}>{v.toFixed(2)}</span>)}
    </div>
)

const window3 = [0, 1, 2, 3, 4, 5, 6, 7, 8]

// conv layer의 칸 하나가 어떻게 계산됐는지 실제 숫자로 보여 준다.
const Arithmetic = ({trace, unit, w}: {trace: CnnTrace; unit: Unit; w: Record<string, Tensor>}) => {
    const t = useTr()
    if (unit.layer !== "relu1" && unit.layer !== "relu2") {
        return <p className="hint">{t(
            "Select a unit of a convolutional layer to display the computation of its value.",
            "Convolutional layer의 unit을 선택하면 값의 계산 과정이 표시된다.")}</p>
    }
    const first = unit.layer === "relu1"
    const source = first ? trace.input : trace.pool1
    const [kernel, bias] = first ? [w["conv1.w"], w["conv1.b"]] : [w["conv2.w"], w["conv2.b"]]
    const parts = Array.from({length: source.maps}, (_, m) => {
        const patch = window3.map((i) => at(source, m, unit.row - 1 + Math.floor(i / 3), unit.col - 1 + i % 3))
        const k = window3.map((i) => kernel.data[(unit.map * source.maps + m) * 9 + i])
        return {m, patch, k, sum: patch.reduce((s, v, i) => s + v * k[i], 0)}
    })
    // 앞 layer의 map이 여럿이면 결과에 가장 크게 기여한 것을 펼쳐 보인다.
    const main = parts.reduce((a, b) => (Math.abs(b.sum) > Math.abs(a.sum) ? b : a))
    const rest = parts.reduce((s, p) => s + p.sum, 0) - main.sum
    const b = bias.data[unit.map]
    const total = main.sum + rest + b
    const top = Math.max(...main.patch, 1e-6)
    const reach = Math.max(...main.k.map(Math.abs))
    const f = (v: number) => v.toFixed(2)
    return (
        <div className="arithmetic">
            <figure><Grid values={main.patch} color={(v) => css(heat(0.75 * v / top))}/>
                <figcaption>{first ? t("input region", "입력 영역") : t(`region of map ${main.m + 1}`, `${main.m + 1}번 map의 영역`)}</figcaption>
            </figure>
            <span>×</span>
            <figure><Grid values={main.k} color={(v) => css(signed(0.8 * v / reach))}/>
                <figcaption>{t(`kernel ${unit.map + 1}`, `${unit.map + 1}번 kernel`)}</figcaption>
            </figure>
            <p>
                = {f(main.sum)}
                {!first && <> + {f(rest)} <small>({t("the other 7 maps", "나머지 map 7개")})</small></>}
                {" "}+ {f(b)} <small>(bias)</small> = <strong>{f(total)}</strong><br/>
                ReLU → <strong>{f(Math.max(total, 0))}</strong>
            </p>
        </div>
    )
}

// 처음에는 첫 conv layer에서 activation이 가장 큰 칸을 고른다.
export const strongest = ({relu1: {data, size}}: CnnTrace): Unit => {
    const i = data.indexOf(Math.max(...data))
    return {layer: "relu1", map: Math.floor(i / size / size), row: Math.floor(i / size) % size, col: i % size}
}

const Loaded = ({weights}: {weights: Weights}) => {
    const t = useTr()
    const [image, setImage] = useState(SAMPLES[2])
    const [unit, setUnit] = useState(() => strongest(forward(weights, SAMPLES[2])))
    const trace = useMemo(() => forward(weights, image), [weights, image])
    const best = trace.probs.indexOf(Math.max(...trace.probs))
    return (
        <>
            <CnnView trace={trace} unit={unit} onPick={setUnit}/>
            <p className="hint">{t(
                "Figure 1. Activations of each layer. Orange lines connect the selected unit to the region of the preceding layer on which it depends.",
                "그림 1. 각 layer의 activation. 주황색 선은 선택한 unit과 그 unit이 의존하는 이전 layer의 영역을 잇는다.")}</p>
            <div className="bench">
                <div>
                    <DigitPad image={image} onDraw={setImage}/>
                    <p className="hint">{t("Input (drawing area)", "입력(직접 그릴 수 있음)")}</p>
                    <div className="row">
                        {SAMPLES.map((s, d) => (
                            <button key={d} className={s === image ? "chip on" : "chip"} onClick={() => setImage(s)}>{d}</button>
                        ))}
                    </div>
                </div>
                <div>
                    <p className="verdict" aria-live="polite">
                        {image.some((v) => v > 0)
                            ? <>{t("prediction", "예측")} <strong>{best}</strong> <span>{(100 * trace.probs[best]).toFixed(1)}%</span></>
                            : t("The input is empty.", "입력이 비어 있다.")}
                    </p>
                    <Arithmetic trace={trace} unit={unit} w={weights.tensors}/>
                </div>
            </div>
        </>
    )
}

const CnnLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("digits_cnn")
    return (
        <section className="lab">
            {weights ? <Loaded weights={weights}/>
                : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default CnnLab
