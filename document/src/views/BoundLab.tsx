import {useMemo, useState} from "react"
import {gaussianBound, gaussianNoise} from "../engine/contrastive"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import Range from "../ui/Range"

const SIZES = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
const LOGS = SIZES.map(Math.log)

const BoundLab = () => {
    const t = useTr()
    const [information, setInformation] = useState(4)
    const noise = useMemo(() => gaussianNoise(), [])
    const bound = useMemo(() => gaussianBound(information, SIZES, noise), [information, noise])
    return (
        <section className="lab">
            <div className="row">
                <Range name={t("Mutual information in nats", "Mutual information(nat)")} value={information} range={[0, 10, 0.5]} onChange={setInformation}>
                    <i>I</i>(<i>X</i>; <i>Y</i>) = {information.toFixed(1)} nat
                </Range>
            </div>
            <Chart x={SIZES} logX xLabel={t("batch size N", "batch size N")} yLabel="nat" range={[0, 10]} lines={[
                {name: "log N − InfoNCE", color: "#6366f1", values: bound},
                {name: "log N", color: "#f59e0b", values: LOGS, dashed: true},
                {name: t("mutual information", "mutual information"), color: "#10b981", values: SIZES.map(() => information), dashed: true},
            ]}/>
            <p className="hint">{t(
                "Figure 1. Monte Carlo estimate of the bound for Gaussian vectors with four dimensions, a known mutual information and the exact log density ratio as the score, from 1,024 pairs. The bound follows log N until it approaches the mutual information.",
                "그림 1. Mutual information을 알고 있는 4차원 Gaussian 벡터에서, 정확한 log density ratio를 score로 쓰고 쌍 1,024개로 구한 하한의 Monte Carlo 추정값. 하한은 mutual information에 가까워질 때까지 log N을 따라 커진다.")}</p>
        </section>
    )
}

export default BoundLab
