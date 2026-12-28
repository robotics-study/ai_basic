import {useState} from "react"
import {bestOf, majority, verified} from "../engine/reasoning"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import {M} from "../ui/math"
import Range from "../ui/Range"

const COUNTS = Array.from({length: 33}, (_, i) => 2 * i + 1)

const SamplingChart = () => {
    const t = useTr()
    const [p, setP] = useState(0.4)
    const [wrong, setWrong] = useState(0.1)
    return (
        <section className="lab">
            <div className="row">
                <Range name={t("probability that one sample is correct", "sample 하나가 정답일 확률")} value={p} range={[0, 1, 0.01]} onChange={setP}><M x={`p = ${p.toFixed(2)}`}/></Range>
                <Range name={t("probability that the verifier accepts a wrong answer", "verifier가 오답을 받아들일 확률")} value={wrong} range={[0, 1, 0.01]} onChange={setWrong}><M x={`\\alpha = ${wrong.toFixed(2)}`}/></Range>
            </div>
            <Chart x={COUNTS} range={[0, 1]} xLabel={t("number of samples N", "sample의 수 N")} yLabel={t("probability of a correct answer", "정답일 확률")} lines={[
                {name: t("exact verifier", "정확한 verifier"), color: "#0ea5c6", values: COUNTS.map((n) => bestOf(p, n))},
                {name: t("verifier that accepts wrong answers", "오답을 받아들이는 verifier"), color: "#f59e0b", values: COUNTS.map((n) => verified(p, n, 1, wrong))},
                {name: t("majority vote, two answers", "답이 두 가지일 때의 majority vote"), color: "#f43f5e", values: COUNTS.map((n) => majority(p, n))},
            ]}/>
            <p className="hint">{t(
                "Figure 2. Probability of a correct answer after N independent samples, computed from the formulas of this page. The verifier accepts every correct answer and accepts a wrong one with probability α.",
                "그림 2. 독립적인 sample N개로 정답을 얻을 확률. 이 페이지의 식으로 계산했다. Verifier는 정답을 항상 받아들이고 오답을 확률 α로 받아들인다.")}</p>
        </section>
    )
}

export default SamplingChart
