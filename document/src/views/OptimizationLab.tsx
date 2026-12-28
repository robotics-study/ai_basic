import {useMemo, useRef, useState} from "react"
import {examples, LARGEST, SCALE, torque} from "../engine/arm"
import {matrix, spec} from "../engine/mlp"
import {descend, Kind, Optimizer, optimizer, Point, quadratic, SADDLE, Schedule, schedule, Surface, VALLEY} from "../engine/optimization"
import {Rng} from "../engine/rng"
import {Run} from "../engine/training"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import {M} from "../ui/math"
import Range from "../ui/Range"
import {useFrames} from "../ui/useFrames"
import ArmView, {GRID, Pose} from "./ArmView"
import SurfaceRaceView from "./SurfaceRaceView"
import {scientific} from "../ui/numbers"

const COLORS: Partial<Record<Kind, string>> = {sgd: "#f59e0b", momentum: "#f43f5e", adam: "#0ea5c6", muon: "#8b5cf6"}
const NAMES: Partial<Record<Kind, string>> = {sgd: "SGD", momentum: "momentum", adam: "Adam", muon: "Muon"}
const STEPS = 240

type Ground = "quadratic" | "valley" | "saddle"
const STARTS: Record<Ground, Point> = {quadratic: [-1.8, 1.4], valley: [-1.4, 1.6], saddle: [0.02, 1.6]}

// 이차함수에서는 본문의 정리가 주는 값, 다른 곡면에서는 세 방법이 모두 수렴하는 값을 기준으로 삼는다.
const race = (ground: Ground, kappa: number, factor: number): Optimizer[] => {
    if (ground !== "quadratic") {
        return [optimizer("sgd", 0.1 * factor), optimizer("momentum", 0.02 * factor), optimizer("adam", 0.05 * factor)]
    }
    const root = Math.sqrt(1 / kappa)
    return [
        optimizer("sgd", 2 / (1 / kappa + 1) * factor),
        optimizer("momentum", 4 / (1 + root) ** 2 * factor, {beta1: ((1 - root) / (1 + root)) ** 2}),
        optimizer("adam", 0.05 * factor),
    ]
}

const plain = (v: number): string => (v >= 0.01 ? String(Number(v.toPrecision(3))) : scientific(v))

const SurfaceRace = () => {
    const t = useTr()
    const [ground, setGround] = useState<Ground>("quadratic")
    const [kappa, setKappa] = useState(20)
    const [power, setPower] = useState(0)
    const [noise, setNoise] = useState(0)
    const [from, setFrom] = useState<Point>(STARTS.quadratic)
    const [now, setNow] = useState(STEPS)
    const [running, setRunning] = useState(false)
    const objective: Surface = useMemo(() => (ground === "quadratic" ? quadratic(kappa) : ground === "valley" ? VALLEY : SADDLE), [ground, kappa])
    const runs = useMemo(() => race(ground, kappa, 2 ** power).map((opt) => ({opt, path: descend(opt, objective, from, STEPS, noise, 1)})),
        [ground, kappa, power, objective, from, noise])
    useFrames(running && now < STEPS, () => setNow(now + 1))
    const picture = useMemo(() => ({objective, now, trails: runs.map(({opt, path}) => ({color: COLORS[opt.kind] ?? "", path}))}), [objective, runs, now])
    const steps = useMemo(() => Array.from({length: STEPS + 1}, (_, i) => i), [])
    const lines = useMemo(() => runs.map(({opt, path}) => ({
        name: `${NAMES[opt.kind]} (η = ${plain(opt.lr)})`, color: COLORS[opt.kind] ?? "", values: path.map((p) => objective.value(...p)),
    })), [runs, objective])
    const lost = runs.filter(({path}) => path.length <= STEPS).map(({opt}) => NAMES[opt.kind])
    const choose = (g: Ground) => {
        setGround(g)
        setFrom(STARTS[g])
    }
    return (
        <>
            <div className="row">
                {([["quadratic", t("quadratic", "이차함수")], ["valley", t("curved valley", "휘어진 골짜기")], ["saddle", "saddle point"]] as const).map(([g, name]) => (
                    <button key={g} className={g === ground ? "chip on" : "chip"} onClick={() => choose(g)}>{name}</button>
                ))}
            </div>
            <SurfaceRaceView picture={picture} onStart={setFrom}/>
            <div className="row">
                <button className="primary" onClick={() => {
                    if (now >= STEPS) setNow(0)
                    setRunning(now >= STEPS || !running)
                }}>{running && now < STEPS ? t("Pause", "일시정지") : t("Run", "실행")}</button>
                <Range name="step" value={now} range={[0, STEPS, 1]} onChange={(v) => {
                    setRunning(false)
                    setNow(v)
                }}>step {now}</Range>
                <Range name={t("learning rate factor", "learning rate의 배율")} value={power} range={[-3, 3, 0.5]} onChange={setPower}>
                    {t("learning rate ×", "learning rate ×")} {plain(2 ** power)}
                </Range>
                {ground === "quadratic" && <Range name="condition number" value={kappa} range={[1, 100, 1]} onChange={setKappa}><M x={`\\kappa = ${kappa}`}/></Range>}
                <Range name={t("gradient noise", "gradient noise")} value={noise} range={[0, 1, 0.05]} onChange={setNoise}><M x={`\\sigma = ${noise}`}/></Range>
            </div>
            {lost.length > 0 && <p className="hint">{t(`Diverged: ${lost.join(", ")}.`, `발산: ${lost.join(", ")}.`)}</p>}
            <Chart x={steps} lines={lines} logY range={[1e-12, 1e2]} cursor={now} xLabel="step" yLabel="J(θ)"/>
            <p className="hint">{t(
                "Figure 1a. Iterates on a function of two parameters. Every dot is one step, and the height is the square root of the objective. On the quadratic, factor 1 is the optimal learning rate of the theorems for SGD and momentum, and momentum also uses the optimal β. On the other surfaces β = 0.9. Selecting a position on the surface sets the starting point. Paths that leave the square are not drawn.",
                "그림 1a. 파라미터가 두 개인 함수에서의 반복. 점 하나가 한 step이고 높이는 목적함수의 제곱근이다. 이차함수에서 배율 1은 SGD와 momentum에 대해 정리가 주는 최적 learning rate이며, momentum은 최적 β도 사용한다. 다른 곡면에서는 β = 0.9이다. 곡면의 위치를 선택하면 시작점이 바뀐다. 정사각형을 벗어난 경로는 그리지 않는다.")}</p>
        </>
    )
}

const SET = examples(256, new Rng(0))
const NET = spec([2, 32, 32, 32, 1], {activation: "tanh", gain: 1})
const RATES: Array<[Kind, number]> = [["sgd", 0.3], ["momentum", 0.1], ["adam", 0.01], ["muon", 0.01]]
const TOTAL = 600
const PER_FRAME = 3
const EVERY = 6                     // 전체 loss를 재는 간격

interface Racer {
    kind: Kind
    run: Run
    losses: number[]
}

const line = (factor: number, seed: number): Racer[] => RATES.map(([kind, lr]) => {
    const run = new Run(NET, optimizer(kind, lr * factor, {hidden: ["W2", "W3"]}), SET, 32, seed)
    return {kind, run, losses: [run.loss()]}
})

const NetworkRace = () => {
    const t = useTr()
    const [power, setPower] = useState(0)
    const [plan, setPlan] = useState<Schedule>("constant")
    const [seed, setSeed] = useState(1)
    const [kind, setKind] = useState<Kind>("adam")
    const [pose, setPose] = useState<Pose>([0.6, 0.9])
    const [running, setRunning] = useState(false)
    // Run은 제자리에서 바뀌므로 step 수를 상태로 두어 다시 그린다.
    const racers = useRef<Racer[]>()
    racers.current ??= line(1, 1)
    const [step, setStep] = useState(0)
    const reset = (factor = power, next = seed) => {
        racers.current = line(2 ** factor, next)
        setRunning(false)
        setStep(0)
    }
    useFrames(running && step < TOTAL, () => {
        for (let i = step; i < step + PER_FRAME; i++) racers.current?.forEach(({run, losses}) => {
            // 발산한 신경망은 더 계산하지 않는다.
            if (!Number.isFinite(losses[losses.length - 1])) return
            run.advance(schedule(plan, i, TOTAL))
            if ((i + 1) % EVERY === 0) losses.push(run.loss())
        })
        setStep(step + PER_FRAME)
    })
    const chosen = racers.current.find((r) => r.kind === kind) ?? racers.current[0]
    const picture = useMemo(() => ({fitted: chosen.run.output(GRID).data, pose}), [chosen, step, pose])
    const [q1, q2] = pose
    const [want, got] = [torque(q1, q2), chosen.run.output(matrix(1, 2, [q1 * SCALE, q2 * SCALE])).data[0] * LARGEST]
    const x = Array.from({length: TOTAL / EVERY + 1}, (_, i) => i * EVERY)
    const lines = racers.current.map((r) => ({name: `${NAMES[r.kind]} (η = ${plain(r.run.opt.lr)})`, color: COLORS[r.kind] ?? "", values: r.losses}))
    return (
        <>
            <div className="row">
                <span>{t("displayed model", "그림에 표시할 모델")}</span>
                {RATES.map(([k]) => <button key={k} className={k === kind ? "chip on" : "chip"} onClick={() => setKind(k)}>{NAMES[k]}</button>)}
            </div>
            <ArmView picture={picture} onPose={setPose}/>
            <div className="row">
                <button className="primary" disabled={step >= TOTAL} onClick={() => setRunning(!running)}>{running && step < TOTAL ? t("Pause", "일시정지") : t("Train", "학습")}</button>
                <button className="chip" onClick={() => reset()}>{t("Reset", "초기화")}</button>
                <button className="chip" onClick={() => {
                    setSeed(seed % 100 + 1)
                    reset(power, seed % 100 + 1)
                }}>{t(`Next initial weights (seed ${seed})`, `다음 초깃값 (seed ${seed})`)}</button>
                <Range name={t("learning rate factor", "learning rate의 배율")} value={power} range={[-3, 3, 0.5]} onChange={(v) => {
                    setPower(v)
                    reset(v)
                }}>learning rate × {plain(2 ** power)}</Range>
                {(["constant", "linear", "cosine"] as const).map((s) => <button key={s} className={s === plan ? "chip on" : "chip"} onClick={() => {
                    setPlan(s)
                    reset()
                }}>{s}</button>)}
            </div>
            <div className="formula" aria-live="off">
                <M x={`q = (${q1.toFixed(2)},\\; ${q2.toFixed(2)})\\,\\text{rad}, \\quad \\tau = ${want.toFixed(2)}\\,\\text{N m}, \\quad \\hat\\tau = ${Number.isFinite(got) ? got.toFixed(2) : "\\text{overflow}"}`}/>
            </div>
            <Chart x={x} lines={lines} logY range={[1e-6, 10]} cursor={step} xLabel="step" yLabel={t("loss on all 256 poses", "자세 256개 전체의 loss")}/>
            <p className="hint">{t(
                "Figure 1b. A network with three hidden layers of 32 tanh units learns the gravity torque at the shoulder of a two-link arm from 256 poses, with batches of 32. Left: the arm at the marked pose. Middle: the exact torque over the two joint angles. Right: the function of the displayed model. All optimizers start from the same weights and read the same batches. Selecting a position on a surface changes the pose. Changing the seed, the learning rate or the schedule restarts the training.",
                "그림 1b. 32개의 tanh unit으로 된 hidden layer가 세 개인 신경망이 2-link arm의 어깨에 걸리는 중력 torque를 자세 256개에서 학습한다. Batch size는 32이다. 왼쪽은 표시한 자세의 arm, 가운데는 두 관절 각도에 대한 정확한 torque, 오른쪽은 선택한 모델의 함수이다. 모든 optimizer는 같은 weight에서 시작하고 같은 batch를 읽는다. 곡면의 위치를 선택하면 자세가 바뀐다. Seed, learning rate, schedule을 바꾸면 학습을 처음부터 다시 한다.")}</p>
        </>
    )
}

const OptimizationLab = () => {
    const t = useTr()
    const [network, setNetwork] = useState(false)
    return (
        <section className="lab">
            <div className="row">
                <button className={network ? "chip" : "chip on"} onClick={() => setNetwork(false)}>{t("two parameters", "파라미터 두 개")}</button>
                <button className={network ? "chip on" : "chip"} onClick={() => setNetwork(true)}>{t("network", "신경망")}</button>
            </div>
            {network ? <NetworkRace/> : <SurfaceRace/>}
        </section>
    )
}

export default OptimizationLab
