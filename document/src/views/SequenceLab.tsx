import {useMemo, useState} from "react"
import * as lstm from "../engine/lstm"
import * as rnn from "../engine/rnn"
import {Weights} from "../engine/weights"
import {useTr} from "../i18n"
import LagChart from "../ui/LagChart"
import {usePrefix} from "../ui/usePrefix"
import {useWeights} from "../ui/useWeights"
import {M} from "../ui/math"
import LayerView, {Kind, Link, PlaneName, StepData, Unit} from "./LayerView"
import {explain, planesOf} from "./unitDetail"
import {Reading, topPredictions, useWriter, Writer} from "./Writer"

const NONE: Link[] = []
const NAMES: Record<PlaneName, string> = {
    hPrev: "h(t-1)", cPrev: "c(t-1)", h: "h(t)", c: "c(t)",
    forget: "forget gate", input: "input gate", output: "output gate", candidate: "candidate",
}
const LIMIT = 200
const relative = (values: number[]) => values.map((v) => v / values[values.length - 1])

const Loaded = ({kind, models}: {kind: Kind; models: Record<Kind, Weights>}) => {
    const t = useTr()
    const alphabet = String(models[kind].about.alphabet)
    const writer = useWriter(alphabet, LIMIT)
    const {tokens, now} = writer
    const plain = usePrefix(tokens, (x, known: rnn.RnnStep[]) => rnn.run(models.rnn, x, known))
    const gated = usePrefix(tokens, (x, known: lstm.LstmStep[]) => lstm.run(models.lstm, x, known))
    const scores = (kind === "rnn" ? plain : gated)[tokens.length - 1].scores

    // 두 모델 모두 자기가 가장 유력하게 본 글자에 대한 gradient norm을 잰다.
    const reach = useMemo(() => {
        const favourite = (s: Float64Array) => s.indexOf(Math.max(...s))
        return {
            rnn: relative(rnn.gradientNorms(models.rnn, plain, favourite(plain[plain.length - 1].scores))),
            lstm: relative(lstm.gradientNorms(models.lstm, gated, favourite(gated[gated.length - 1].scores))),
        }
    }, [models, plain, gated])

    const step = useMemo((): StepData => ({
        planes: planesOf(kind, plain, gated, now), token: tokens[now],
        predictions: topPredictions((kind === "rnn" ? plain : gated)[now].scores, writer, 10),
        // writer에서 예측에 쓰는 것은 temperature뿐이다.
    }), [tokens, plain, gated, now, kind, writer.temperature])
    const [unit, setUnit] = useState<Unit>({plane: kind === "rnn" ? "h" : "c", k: 119})
    const detail = useMemo(() => explain(kind, models[kind], unit, step, gated[now]), [kind, models, unit, step, gated, now])

    return (
        <>
            <LayerView kind={kind} alphabet={alphabet} step={step} unit={unit} links={detail?.links ?? NONE}
                       usesInput={detail?.usesInput ?? false} onPick={setUnit}/>
            <div className="formula">
                <small>{t(`selected unit: ${NAMES[unit.plane]}, component ${unit.k + 1}`, `선택한 unit: ${NAMES[unit.plane]}의 ${unit.k + 1}번째 성분`)}</small>
                {detail ? <M x={detail.formula}/> : <span>{t("State carried over from the previous step.", "이전 step에서 전달된 상태이다.")}</span>}
            </div>
            <Reading writer={writer}/>
            <p className="hint">{kind === "rnn" ? t(
                "Figure 1. Layers of the RNN at the selected step. The input layer consists of the one-hot character x(t) and the previous hidden state h(t-1). Each plane shows all 256 components; cyan is positive and red is negative. Selecting a unit displays its computation and the 14 components of h(t-1) that contribute most.",
                "그림 1. 선택한 step에서 RNN의 layer. 입력 layer는 글자의 one-hot 벡터 x(t)와 이전 hidden state h(t-1)로 이루어진다. 각 판은 256개 성분 전체이며, 하늘색은 양수, 빨간색은 음수이다. Unit을 선택하면 계산식과, h(t-1)에서 기여가 가장 큰 14개 성분이 표시된다.") : t(
                "Figure 1. Layers of the LSTM at the selected step. The gate layer is computed from x(t) and h(t-1); gates range from dark (0) to yellow (1). The cell c(t) combines c(t-1), the forget and input gates and the candidate, component by component. The hidden state h(t) is tanh of the cell multiplied by the output gate. Selecting a unit displays its computation and its inputs.",
                "그림 1. 선택한 step에서 LSTM의 layer. Gate layer는 x(t)와 h(t-1)로 계산되며, gate는 0에서 어둡고 1에서 노랗다. Cell c(t)는 c(t-1), forget gate, input gate, candidate를 성분별로 결합한 것이다. Hidden state h(t)는 cell의 tanh에 output gate를 곱한 것이다. Unit을 선택하면 계산식과 입력 unit이 표시된다.")}</p>
            <Writer writer={writer} scores={scores}>
                <p className="hint">{kind === "rnn" ? t(
                    "Norm of the gradient of the loss with respect to h(t), divided by its value at the last step",
                    "Loss의 h(t)에 대한 gradient의 norm을 마지막 step의 값으로 나눈 것") : t(
                    "Norm of the gradient of the loss with respect to h(t) (RNN) and c(t) (LSTM), divided by its value at the last step",
                    "Loss의 h(t)(RNN), c(t)(LSTM)에 대한 gradient의 norm을 마지막 step의 값으로 나눈 것")}</p>
                <LagChart series={(kind === "rnn" ? ["rnn"] as const : ["rnn", "lstm"] as const).map((k) => ({
                    name: k.toUpperCase(), color: k === "rnn" ? "#f43f5e" : "#0ea5c6", values: [...reach[k]].reverse(),
                }))}/>
            </Writer>
        </>
    )
}

const SequenceLab = ({kind}: {kind: Kind}) => {
    const t = useTr()
    const plain = useWeights("story_rnn")
    const gated = useWeights("story_lstm")
    const error = plain.error ?? gated.error
    return (
        <section className="lab">
            {plain.weights && gated.weights
                ? <Loaded kind={kind} models={{rnn: plain.weights, lstm: gated.weights}}/>
                : <p className="notice">{error ?? t("Loading the weights…", "weight를 받는 중…")}</p>}
        </section>
    )
}

export default SequenceLab
