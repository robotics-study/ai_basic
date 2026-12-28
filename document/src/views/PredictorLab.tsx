import {useMemo, useState} from "react"
import {fixedPoints, FlowMode, predictorFlow} from "../engine/contrastive"
import {useTr} from "../i18n"
import Chart, {Line} from "../ui/Chart"
import Range from "../ui/Range"

const STEPS = 1600
const DT = 0.05
const EVERY = 8                     // 그래프에 그리는 간격
const TIME = Array.from({length: STEPS / EVERY + 1}, (_, i) => i * EVERY * DT)
const MODES: Array<[FlowMode, string]> = [["both", "#6366f1"], ["no stop-gradient", "#f43f5e"], ["no predictor", "#f59e0b"]]

const PredictorLab = () => {
    const t = useTr()
    const [decay, setDecay] = useState(0.08)
    const [spread, setSpread] = useState(0.5)
    const [start, setStart] = useState(0.4)
    const stable = fixedPoints(spread, decay)
    const lines = useMemo((): Line[] => MODES.map(([mode, color]) => {
        const path = predictorFlow(0.8, mode === "no predictor" ? 1 : start, spread, decay, mode, STEPS, DT)
        return {name: mode, color, values: TIME.map((_, i) => Math.abs(path[i * EVERY][0]))}
    }), [decay, spread, start])
    const names: Record<string, string> = {
        "both": t("predictor and stop-gradient", "predictor와 stop-gradient"), "no stop-gradient": t("without stop-gradient", "stop-gradient 없음"),
        "no predictor": t("without predictor", "predictor 없음"),
    }
    return (
        <section className="lab">
            <div className="row">
                <Range name={t("Weight decay", "Weight decay")} value={decay} range={[0, 0.25, 0.01]} onChange={setDecay}>η = {decay.toFixed(2)}</Range>
                <Range name={t("Variance added by the augmentation", "Augmentation이 더하는 분산")} value={spread} range={[0, 1, 0.05]} onChange={setSpread}>σ² = {spread.toFixed(2)}</Range>
                <Range name={t("Initial predictor", "Predictor의 초깃값")} value={start} range={[0, 1, 0.05]} onChange={setStart}>p<sub>0</sub> = {start.toFixed(2)}</Range>
            </div>
            <Chart x={TIME} xLabel={t("time t", "시간 t")} yLabel="|w|" range={[0, 1]} lines={[
                ...lines.map((l) => ({...l, name: names[l.name]})),
                {name: t("stable solution", "안정한 해"), color: "#10b981", dashed: true, values: TIME.map(() => (stable ? stable[1] : NaN))},
            ]}/>
            <p className="hint">{t(
                "Figure 2. Absolute value of the weight of the linear encoder under gradient descent from w = 0.8. Without a predictor, p = 1. The dashed line is the stable solution of the theorem, drawn where it exists. Without weight decay the difference between the squares of w and p does not decay, and the final w depends on the start.",
                "그림 2. w = 0.8에서 시작한 gradient descent에서 linear encoder의 weight의 절댓값. Predictor가 없으면 p = 1이다. 점선은 정리의 안정한 해이며 존재할 때에만 그린다. Weight decay가 없으면 w와 p의 제곱의 차가 줄지 않으므로 마지막 w는 초깃값에 따라 달라진다.")}</p>
        </section>
    )
}

export default PredictorLab
