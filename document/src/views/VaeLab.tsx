import {useMemo, useRef, useState} from "react"
import {Rng} from "../engine/rng"
import {aggregate, bound, encode, hiddenUnits, load, logEvidence, sigmoid, Table, tabulate} from "../engine/vae"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import DigitPad from "../ui/DigitPad"
import {M} from "../ui/math"
import {useFrames} from "../ui/useFrames"
import {useWeights} from "../ui/useWeights"
import {SAMPLES} from "./CnnLab"
import VaeView, {CLASS_COLORS, LATENT_GRID, LatentMap} from "./VaeView"

const BETAS = [1, 4, 16]
const BUDGET = 20                   // 화면 하나에서 계산에 쓰는 시간(ms)
const f = (v: number) => v.toFixed(2)

const latentMap = ({tensors, about}: Weights): LatentMap => ({
    points: tensors["test.mean"].data, labels: about.labels as number[],
    density: aggregate(tensors["test.mean"].data, tensors["test.logvar"].data, LATENT_GRID),
})

interface LoadedProps {
    weights: Weights
    image: number[]
    onImage: (image: number[]) => void
}

const Loaded = ({weights, image, onImage}: LoadedProps) => {
    const t = useTr()
    const vae = useMemo(() => load(weights), [weights])
    const map = useMemo(() => latentMap(weights), [weights])
    // 고른 z가 없으면 q의 평균을 쓴다.
    const [picked, setPicked] = useState<[number, number] | null>(null)
    const [pixel, setPixel] = useState(14 * 28 + 14)
    const [draws, setDraws] = useState(0)
    // 학습에 쓴 이미지가 이진값이므로 그린 그림도 0과 1로 바꾼다.
    const x = useMemo(() => image.map((v) => Number(v > 0.5)), [image])
    const q = useMemo(() => {
        const {mean, logvar} = encode(vae, x)
        return {mean, std: logvar.map((v) => Math.exp(v / 2)), units: hiddenUnits(vae.enc, x), bound: bound(vae, x)}
    }, [vae, x])
    // log p(x)는 latent space 전체에 대한 합이다. 표를 한 번 만들어 두면 이미지마다 곧바로 구할 수 있다.
    const [table, setTable] = useState<Table | null>(null)
    const work = useRef(tabulate(vae))
    useFrames(!table, () => {
        for (const end = performance.now() + BUDGET; performance.now() < end;) {
            const {done, value} = work.current.next()
            // 끝난 뒤 화면이 바뀌기 전에 한 번 더 불리면 값이 없다. 그때 받은 표를 지우면 안 된다.
            if (done) return setTable((old) => value ?? old)
        }
    })
    const logPx = useMemo(() => table && logEvidence(vae, table, x), [vae, table, x])
    const z: [number, number] = picked ?? [q.mean[0], q.mean[1]]
    const [z1, z2] = z
    const decoded = useMemo(() => {
        const hidden = hiddenUnits(vae.dec, [z1, z2])
        const {W3, b3} = vae.dec
        const logits = Float64Array.from(b3.data, (b, r) => hidden.reduce((sum, h, c) => sum + W3.data[r * W3.cols + c] * h, b))
        return {hidden, logits, p: logits.map(sigmoid)}
    }, [vae, z1, z2])
    const picture = useMemo(() => {
        const {W3} = vae.dec
        return {
            map, input: x, encoderUnits: q.units, mean: q.mean, std: q.std, z: [z1, z2] as [number, number], decoderUnits: decoded.hidden, output: decoded.p,
            pixel, pull: Array.from(decoded.hidden, (h, c) => h * W3.data[pixel * W3.cols + c]),
        }
    }, [vae, map, x, q, z1, z2, decoded, pixel])
    const bias = vae.dec.b3.data[pixel]
    const {reconstruction, kl, elbo} = q.bound
    const waiting = `\\text{${t("(computing)", "(계산 중)")}}`
    const draw = () => {
        const eps = new Rng(draws).normals(2)
        setDraws(draws + 1)
        setPicked([q.mean[0] + q.std[0] * eps[0], q.mean[1] + q.std[1] * eps[1]])
    }
    return (
        <>
            <VaeView picture={picture} onLatent={setPicked} onPixel={setPixel}/>
            <div className="row">
                {CLASS_COLORS.map((color, d) => <span key={d}><i style={{display: "inline-block", width: 10, height: 10, borderRadius: 5, background: color, marginRight: 4}}/>{d}</span>)}
            </div>
            <p className="hint">{t(
                "Figure 1. An image x, the hidden units of the encoder, the latent space, the hidden units of the decoder, and the probability of every pixel. The small spheres are the means of q(z|x) for 1,000 test images, colored by class, and the height is the square root of the aggregate posterior density. The ellipses mark one and two standard deviations of q(z|x) for the displayed image. Selecting a position on the surface decodes that point, and selecting an output pixel displays its computation.",
                "그림 1. 이미지 x, encoder의 hidden unit, latent space, decoder의 hidden unit, 각 pixel의 확률. 작은 구는 시험 이미지 1,000장에 대한 q(z|x)의 평균이고 색은 class이다. 높이는 aggregate posterior density의 제곱근이다. 타원은 표시한 이미지에 대한 q(z|x)의 표준편차 1배와 2배이다. 곡면의 위치를 선택하면 그 점을 decode하고, 출력 pixel을 선택하면 계산 과정이 표시된다.")}</p>
            <div className="bench">
                <div>
                    <DigitPad image={image} onDraw={(next) => {
                        setPicked(null)
                        onImage(next)
                    }}/>
                    <p className="hint">{t("Input (drawing area)", "입력(직접 그릴 수 있음)")}</p>
                    <div className="row">
                        {SAMPLES.map((s, d) => (
                            <button key={d} className={s === image ? "chip on" : "chip"} onClick={() => {
                                setPicked(null)
                                onImage(s)
                            }}>{d}</button>
                        ))}
                    </div>
                </div>
                <div>
                    <div className="row">
                        <button className="primary" onClick={draw}>{t("Sample z from q(z|x)", "q(z|x)에서 z 추출")}</button>
                        <button className="chip" onClick={() => setPicked(null)}>{t("Mean of q(z|x)", "q(z|x)의 평균")}</button>
                    </div>
                    <div className="formula" aria-live="off">
                        <M x={`q(\\boldsymbol{z} \\mid \\boldsymbol{x}):\\; \\boldsymbol{\\mu} = (${f(q.mean[0])},\\, ${f(q.mean[1])}), \\quad \\boldsymbol{\\sigma} = (${f(q.std[0])},\\, ${f(q.std[1])})`}/>
                        <M x={`\\text{ELBO} = ${f(reconstruction)} - ${f(kl)} = ${f(elbo)}`}/>
                        <M x={`\\log p(\\boldsymbol{x}) = ${logPx === null ? waiting : f(logPx)}, \\quad \\text{gap} = ${logPx === null ? waiting : f(logPx - elbo)}`}/>
                        <M x={`\\boldsymbol{z} = (${f(z1)},\\, ${f(z2)})`}/>
                        <M x={`p(x_i = 1 \\mid \\boldsymbol{z}) = \\sigma(${f(decoded.logits[pixel] - bias)} ${bias < 0 ? "-" : "+"} ${f(Math.abs(bias))}) = ${f(decoded.p[pixel])}`}/>
                    </div>
                </div>
            </div>
        </>
    )
}

const VaeLab = () => {
    const t = useTr()
    const [beta, setBeta] = useState(BETAS[0])
    const [image, setImage] = useState(SAMPLES[2])
    const {weights, error} = useWeights(`digits_vae_${beta}`)
    return (
        <section className="lab">
            <div className="row">
                {BETAS.map((b) => <button key={b} className={b === beta ? "chip on" : "chip"} onClick={() => setBeta(b)}>β = {b}</button>)}
            </div>
            {weights ? <Loaded key={String(weights.about.beta)} weights={weights} image={image} onImage={setImage}/>
                : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default VaeLab
