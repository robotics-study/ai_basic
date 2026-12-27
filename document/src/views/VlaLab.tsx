import {useEffect, useMemo, useState} from "react"
import {CELLS, SceneObject} from "../engine/scenes"
import {done, goal as makeGoal, Goal, LIMIT, place, render, step, World} from "../engine/tabletop"
import {act, Decision} from "../engine/vla"
import {see} from "../engine/clip"
import {forward, imageTokens} from "../engine/vlm"
import {softmax, Weights} from "../engine/weights"
import {useTr} from "../i18n"
import {useWeights} from "../ui/useWeights"
import RobotView from "./RobotView"
import SceneEditor, {Picture} from "./SceneEditor"
import VlmView, {PATCHES, VlmData} from "./VlmView"

const START: SceneObject[] = [{cell: 0, color: "red", shape: "circle"}, {cell: 1, color: "blue", shape: "cross"}, {cell: 3, color: "yellow", shape: "square"}]
const HOME: [number, number] = [16, 16]

interface Run {
    world: World
    steps: number
    decision: Decision | null
    jump: boolean
}

const fresh = (scene: SceneObject[]): Run => ({world: place(scene, ...HOME), steps: 0, decision: null, jump: true})

// 각 물체를 비어 있는 각 칸으로 옮기라는 instruction.
export const instructions = (world: World): Goal[] => {
    const empty = CELLS.map((_, c) => c).filter((c) => !world.things.some((t) => Math.floor(t.y / 16) * 2 + Math.floor(t.x / 16) === c))
    return world.things.flatMap((_, i) => empty.map((c) => makeGoal(world, i, c)))
}

const Loaded = ({w}: {w: Weights}) => {
    const t = useTr()
    const [scene, setScene] = useState<SceneObject[]>(START)
    const [cell, setCell] = useState(0)
    const [run, setRun] = useState<Run>(() => fresh(START))
    const [pick, setPick] = useState(0)
    const [playing, setPlaying] = useState(false)
    const [block, setBlock] = useState(2)
    const goals = useMemo(() => instructions(place(scene, ...HOME)), [scene])
    const goal = goals[Math.min(pick, goals.length - 1)] as Goal | undefined
    const image = useMemo(() => render(run.world), [run.world])
    const finished = goal !== undefined && done(run.world, goal)
    const over = finished || run.steps >= LIMIT

    const advance = () => {
        if (!goal) return
        setRun((r) => {
            if (done(r.world, goal) || r.steps >= LIMIT) return r
            const decision = act(w, render(r.world), goal.words)
            return {world: step(r.world, decision.dx, decision.dy, decision.close), steps: r.steps + 1, decision, jump: false}
        })
    }
    useEffect(() => {
        if (!playing) return
        if (over) {
            setPlaying(false)
            return
        }
        const timer = setTimeout(advance, 320)
        return () => clearTimeout(timer)
    })
    const restart = (next: SceneObject[] = scene) => {
        setPlaying(false)
        setRun(fresh(next))
    }

    // 다음 행동을 고르는 계산. 그림 1이 이것을 보여 준다.
    const figure = useMemo((): VlmData | null => {
        if (!goal) return null
        const decision = act(w, image, goal.words)
        const seen = imageTokens(w, w, image)
        const result = forward(w, seen, decision.tokens.slice(0, -1))
        const vocabulary = w.about.vocabulary as string[]
        const reader = PATCHES + goal.words.length
        const heads = result.weights[block]
        const probs = softmax(result.scores[reader])
        const ranked = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 6)
        return {
            image, features: see(w, image).stream[3].slice(1), tokens: seen, names: decision.tokens.slice(0, -1).map((i) => vocabulary[i]),
            stream: result.stream[block + 1],
            weights: heads[0].map((_, i) => heads[0][i].map((_, j) => heads.reduce((s, h) => s + h[i][j], 0) / heads.length)),
            reader, predictions: ranked.map((i) => ({char: vocabulary[i], probability: probs[i]})),
        }
    }, [w, image, goal, block])
    const latest = run.decision
    return (
        <>
            <SceneEditor scene={scene} cell={cell} onCell={setCell} onChange={(next) => {
                setScene(next)
                setPick(0)
                restart(next)
            }}/>
            <div className="row questions">
                {goals.length ? goals.map((g, i) => (
                    <button key={g.words.join(" ")} className={g === goal ? "chip on" : "chip"} onClick={() => {
                        setPick(i)
                        restart()
                    }}>{g.words.join(" ")}</button>
                )) : <span className="notice">{t("Every cell is occupied, so there is nowhere to put an object.", "모든 칸이 차 있어 물체를 옮길 곳이 없다.")}</span>}
            </div>
            <div className="robot">
                <div><RobotView world={run.world} jump={run.jump}/></div>
                <div className="camera">
                    <Picture image={image} size={176}/>
                    <small>{t("camera input (32×32)", "카메라 입력(32×32)")}</small>
                    {latest && latest.slots.map(({names, probs}, s) => (
                        <div key={s} className="slot">
                            {names.map((n, i) => (
                                <span key={n} title={`${n} ${(100 * probs[i]).toFixed(1)}%`} className={probs[i] === Math.max(...probs) ? "on" : undefined}
                                      style={{opacity: 0.25 + 0.75 * probs[i]}}>{n.replace(/^[xy]/, "")}</span>
                            ))}
                        </div>
                    ))}
                </div>
            </div>
            <div className="row">
                <button className="primary" disabled={!goal || over} onClick={() => setPlaying(!playing)}>{playing ? t("Pause", "일시 정지") : t("Run", "실행")}</button>
                <button className="chip" disabled={!goal || over || playing} onClick={advance}>{t("One step", "한 step")}</button>
                <button className="chip" onClick={() => restart()}>{t("Reset", "처음으로")}</button>
                <span role="status">{t(`step ${run.steps}`, `step ${run.steps}`)}{finished ? t(" · done", " · 완료") : run.steps >= LIMIT ? t(` · not done within ${LIMIT} steps`, ` · ${LIMIT} step 안에 끝내지 못함`) : ""}</span>
            </div>
            <p className="hint">{t(
                "Figure 2. The model controls a SCARA arm over the table. Its only visual input is the 32×32 camera image, in which the gripper is a white outline when open and a white square when closed. Each step it decodes three tokens: the move along x, the move along y, and the gripper command. The rows of small numbers show the probability of each choice for the last step.",
                "그림 2. 모델이 탁자 위의 SCARA 팔을 조종한다. 모델의 시각 입력은 32×32 카메라 이미지뿐이며, 이미지에서 gripper는 열렸을 때 흰 테두리, 닫혔을 때 흰 사각형이다. 매 step 세 token을 decode한다. x 방향 이동, y 방향 이동, gripper 명령이다. 작은 숫자 줄은 마지막 step의 각 token 확률이다.")}</p>
            {figure && <>
                <div className="row">
                    {[0, 1, 2].map((i) => <button key={i} className={i === block ? "chip on" : "chip"} onClick={() => setBlock(i)}>block {i + 1}</button>)}
                </div>
                <VlmView data={figure} encoder="ViT (fine-tuned)"/>
                <p className="hint">{t(
                    "Figure 3. The same network as the vision-language model with action tokens added to its vocabulary. It shows the computation of the next x move for the current camera image: the position of ? attends to the image tokens, coloured over the image by weight, and predicts the x token.",
                    "그림 3. Vision-language model과 같은 network의 vocabulary에 action token을 추가한 것이다. 현재 카메라 이미지에서 다음 x 이동을 정하는 계산을 보여 준다. ? 위치가 image token을 참조하여(그림 위의 색이 attention weight) x token을 예측한다.")}</p>
            </>}
        </>
    )
}

const VlaLab = () => {
    const t = useTr()
    const {weights, error} = useWeights("tabletop_vla")
    return <section className="lab">{weights ? <Loaded w={weights}/> : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}</section>
}

export default VlaLab
