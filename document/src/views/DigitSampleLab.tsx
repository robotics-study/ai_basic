import {useMemo, useRef, useState} from "react"
import {clean, guided, keep, step, times} from "../engine/diffusion"
import {Rng} from "../engine/rng"
import {evaluate, NO_CLASS, UnetTrace} from "../engine/unet"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {M} from "../ui/math"
import Range from "../ui/Range"
import {useFrames} from "../ui/useFrames"
import {useWeights} from "../ui/useWeights"
import UnetView from "./UnetView"

const BUDGET = 12                   // 화면 하나에서 계산에 쓰는 시간(ms)
const DIGITS = Array.from({length: 10}, (_, d) => d)

interface Settings {
    digit: number
    w: number
    steps: number
    eta: number
    seed: number
}

interface Shot {
    trace: UnetTrace                // class를 준 평가의 activation
    x: Float64Array
    conditional: Float64Array
    free: Float64Array | null       // class를 주지 않은 예측. w = 0이면 필요하지 않다.
    noise: Float64Array
    w: number
    time: number
}

// 상태 하나에서 noise를 예측하고 다음 상태로 넘어간다. 계산 도중 여러 번 멈춘다.
function* sampler(weights: Weights, {digit, w, steps, eta, seed}: Settings): Generator<Shot | void, void> {
    const rng = new Rng(seed)
    const ts = times(steps)
    let x: Float64Array = Float64Array.from(rng.normals(784))
    for (let i = 0; i < steps; i++) {
        const trace = yield* evaluate(weights, x, ts[i], digit)
        const conditional = trace.out.data
        const free = w > 0 ? (yield* evaluate(weights, x, ts[i], NO_CLASS)).out.data : null
        const noise = free ? guided(conditional, free, w) : conditional
        yield {trace, x, conditional, free, noise, w, time: ts[i]}
        x = step(x, noise, ts[i], ts[i + 1], eta, eta > 0 ? Float64Array.from(rng.normals(784)) : undefined)
    }
}

const START: Settings = {digit: 3, w: 1, steps: 20, eta: 0, seed: 1}
const f = (v: number) => v.toFixed(2)

const Loaded = ({weights}: {weights: Weights}) => {
    const t = useTr()
    const [settings, setSettings] = useState(START)
    const [shots, setShots] = useState<Shot[]>([])
    // 고른 step이 없으면 마지막 step을 표시한다.
    const [picked, setPicked] = useState<number | null>(null)
    const shown = picked ?? Math.max(shots.length - 1, 0)
    const [running, setRunning] = useState(true)
    const [pixel, setPixel] = useState(14 * 28 + 14)
    const work = useRef(sampler(weights, START))
    // 새 sample의 첫 평가가 끝날 때까지 앞의 것을 표시한다.
    const [previous, setPrevious] = useState<Shot | null>(null)
    useFrames(running, () => {
        const found: Shot[] = []
        for (const end = performance.now() + BUDGET; performance.now() < end;) {
            const {done, value} = work.current.next()
            if (value) found.push(value)
            if (done) {
                setRunning(false)
                break
            }
        }
        if (found.length) setShots((old) => [...old, ...found])
    })
    const shot = shots[shown] ?? shots[shots.length - 1] ?? previous
    const restart = (change: Partial<Settings>) => {
        const next = {...settings, ...change}
        work.current = sampler(weights, next)
        setSettings(next)
        setPrevious(shot)
        setShots([])
        setPicked(null)
        setRunning(true)
    }
    const picture = useMemo(() => shot && {
        trace: shot.trace, noisy: shot.x, noise: shot.noise, clean: clean(shot.x, shot.noise, shot.time), pixel,
    }, [shot, pixel])
    if (!shot || !picture) return <p className="notice">{t("Evaluating the network…", "network를 계산하는 중…")}</p>
    const [a, s] = [Math.sqrt(keep(shot.time)), Math.sqrt(1 - keep(shot.time))]
    const [x, e, c] = [shot.x[pixel], shot.noise[pixel], shot.conditional[pixel]]
    const guidance = shot.free
        ? `\\tilde\\epsilon = (1 + ${f(shot.w)}) \\cdot (${f(c)}) - ${f(shot.w)} \\cdot (${f(shot.free[pixel])}) = ${f(e)}`
        : `\\tilde\\epsilon = \\epsilon_\\theta(\\boldsymbol{x}_t, t, c) = ${f(e)}`
    return (
        <>
            <div className="row">
                <span>{t("class", "class")}</span>
                {DIGITS.map((d) => <button key={d} className={d === settings.digit ? "chip on" : "chip"} onClick={() => restart({digit: d})}>{d}</button>)}
            </div>
            <UnetView picture={picture} onPick={setPixel}/>
            <div className="row">
                <button className="primary" onClick={() => {
                    if (!running && shots.length === settings.steps) restart({})
                    else {
                        setPicked(null)
                        setRunning(!running)
                    }
                }}>{running ? t("Pause", "일시정지") : t("Generate", "생성")}</button>
                <Range name={t("displayed step", "표시할 step")} value={shown} range={[0, Math.max(shots.length - 1, 0), 1]} onChange={(v) => {
                    setRunning(false)
                    setPicked(v)
                }}>{t("step", "step")} {Math.min(shown + 1, settings.steps)} / {settings.steps}</Range>
                <Range name="guidance" value={settings.w} range={[0, 6, 0.5]} onChange={(w) => restart({w})}>guidance <M x={`w = ${settings.w}`}/></Range>
                <Range name={t("number of steps", "step 수")} value={settings.steps} range={[5, 50, 5]} onChange={(steps) => restart({steps})}>{t("steps", "step 수")} {settings.steps}</Range>
                <Range name="eta" value={settings.eta} range={[0, 1, 0.25]} onChange={(eta) => restart({eta})}><M x={`\\eta = ${settings.eta}`}/></Range>
                <button className="chip" onClick={() => restart({seed: settings.seed % 100 + 1})}>{t(`Next noise (seed ${settings.seed})`, `다음 noise (seed ${settings.seed})`)}</button>
            </div>
            <div className="formula" aria-live="off">
                <M x={guidance}/>
                <M x={`\\hat x_0 = \\frac{x_t - \\sqrt{1 - \\bar\\alpha}\\, \\tilde\\epsilon}{\\sqrt{\\bar\\alpha}} = \\frac{${f(x)} - ${s.toFixed(3)} \\cdot (${f(e)})}{${a.toFixed(3)}} = ${f((x - s * e) / a)}`}/>
            </div>
            <p className="hint">{t(
                "Figure 1b. Activations of the U-Net at the displayed sampling step for the selected class. Violet pipes carry the maps that are concatenated at equal resolution. The output is the predicted noise, and below it is the resulting estimate of the image. The formula applies to the marked pixel, and selecting a pixel of one of the three images changes it. Changing the class, the guidance, the number of steps, η or the noise starts a new sample.",
                "그림 1b. 선택한 class에 대해 표시한 sampling step에서 U-Net의 activation. 보라색 관은 같은 해상도에서 concatenate하는 map을 전달한다. 출력은 noise의 예측이고, 그 아래는 이 예측으로 구한 이미지의 추정이다. 수식은 표시한 pixel에 대한 값이며, 세 이미지 가운데 하나에서 pixel을 선택하면 바뀐다. Class, guidance, step 수, η, noise를 바꾸면 새 sample을 생성한다.")}</p>
        </>
    )
}

const DigitSampleLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("digits_unet")
    return weights ? <Loaded weights={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>
}

export default DigitSampleLab
