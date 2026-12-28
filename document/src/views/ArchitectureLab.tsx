import {useMemo, useState} from "react"
import {influence, NETWORKS, report, stack, StackSetting, Style} from "../engine/architectures"
import {useTr} from "../i18n"
import Chart from "../ui/Chart"
import {M} from "../ui/math"
import Range from "../ui/Range"
import ArchitectureView from "./ArchitectureView"

type Cost = "multiplications" | "parameters"

const STYLES: Array<[Style, string]> = [["plain", "3×3, 3×3"], ["bottleneck", "bottleneck"], ["separable", "depthwise separable"], ["convnext", "ConvNeXt"]]
const START: StackSetting = {style: "plain", depth: 3, k: 3, dilation: 1, residual: false}

// 1,234,567은 1.23M으로 적는다.
const short = (v: number): string => (v >= 1e9 ? `${(v / 1e9).toFixed(2)}\\,\\mathrm{G}` : v >= 1e6 ? `${(v / 1e6).toFixed(2)}\\,\\mathrm{M}` : v >= 1e3 ? `${(v / 1e3).toFixed(1)}\\,\\mathrm{k}` : String(v))

const ArchitectureLab = () => {
    const t = useTr()
    const [chosen, setChosen] = useState<number | null>(null)       // null이면 직접 정한 구조
    const [setting, setSetting] = useState(START)
    const [cost, setCost] = useState<Cost>("multiplications")
    const [picked, setPicked] = useState(4)
    const net = useMemo(() => (chosen === null ? stack(setting) : NETWORKS[chosen]), [chosen, setting])
    const all = useMemo(() => report(net), [net])
    const rows = useMemo(() => all.slice(0, -1), [all])
    // 구조를 바꾸면 block의 수가 줄 수 있다.
    const block = Math.min(picked, rows.length - 1)
    const total = (key: Cost) => all.reduce((sum, r) => sum + r[key], 0)
    const picture = useMemo(() => {
        const sum = all.reduce((s, r) => s + r[cost], 0)
        return {net, rows, shares: rows.map((r) => r[cost] / sum), picked: block, influence: influence(net, block)}
    }, [net, all, rows, cost, block])
    const change = (next: Partial<StackSetting>) => {
        setSetting({...setting, ...next})
        setChosen(null)
    }
    const row = rows[block]
    const widths = rows.map((r) => 4 * Math.sqrt(r.variance))
    return (
        <section className="lab">
            <div className="row">
                <span>{t("network", "신경망")}</span>
                <button className={chosen === null ? "chip on" : "chip"} onClick={() => setChosen(null)}>{t("custom", "직접 구성")}</button>
                {NETWORKS.map((n, i) => <button key={n.name} className={i === chosen ? "chip on" : "chip"} onClick={() => setChosen(i)}>{n.name}</button>)}
            </div>
            {chosen === null && <>
                <div className="row">
                    <span>block</span>
                    {STYLES.map(([style, name]) => <button key={style} className={style === setting.style ? "chip on" : "chip"} onClick={() => change({style})}>{style === "plain" ? `${setting.k}×${setting.k}, ${setting.k}×${setting.k}` : name}</button>)}
                    <button className={setting.residual ? "chip on" : "chip"} aria-pressed={setting.residual} onClick={() => change({residual: !setting.residual})}>residual connection</button>
                </div>
                <div className="row">
                    <Range name={t("blocks per stage", "stage마다 block의 수")} value={setting.depth} range={[1, 6, 1]} onChange={(depth) => change({depth})}>
                        {t(`${setting.depth} blocks per stage`, `stage마다 block ${setting.depth}개`)}
                    </Range>
                    <Range name={t("kernel size", "kernel 크기")} value={setting.k} range={[3, 9, 2]} onChange={(k) => change({k})}><M x={`k = ${setting.k}`}/></Range>
                    <Range name="dilation" value={setting.dilation} range={[1, 4, 1]} onChange={(dilation) => change({dilation})}><M x={`d = ${setting.dilation}`}/></Range>
                </div>
            </>}
            <ArchitectureView picture={picture} onPick={setPicked}/>
            <div className="row">
                <span>{t("color", "색")}</span>
                <button className={cost === "multiplications" ? "chip on" : "chip"} onClick={() => setCost("multiplications")}>{t("multiplications", "곱셈 횟수")}</button>
                <button className={cost === "parameters" ? "chip on" : "chip"} onClick={() => setCost("parameters")}>{t("parameters", "파라미터")}</button>
                <Range name={t("selected block", "선택한 block")} value={block} range={[0, rows.length - 1, 1]} onChange={setPicked}>{row.name}</Range>
            </div>
            <div className="formula" aria-live="polite">
                <M x={`\\text{${row.name}}: \\quad ${row.maps} \\times ${row.size} \\times ${row.size}, \\quad R = ${row.field}, \\quad J = ${row.step}, \\quad 4\\sigma = ${(4 * Math.sqrt(row.variance)).toFixed(1)}`}/>
                <M x={`${short(row.parameters)} \\text{ ${t("parameters", "파라미터")}}, \\quad ${short(row.multiplications)} \\text{ ${t("multiplications", "곱셈")}}`}/>
                <small>{t("whole network", "신경망 전체")}: <M x={`${short(total("parameters"))}`}/> {t("parameters", "파라미터")}, <M x={`${short(total("multiplications"))}`}/> {t("multiplications", "곱셈")}</small>
            </div>
            <Chart x={rows.map((_, i) => i + 1)} lines={[
                {name: t("receptive field R", "receptive field R"), color: "#f59e0b", values: rows.map((r) => r.field)},
                {name: t("width 4σ of the influence", "영향의 폭 4σ"), color: "#0ea5c6", values: widths},
            ]} range={[0, rows[rows.length - 1].field]} cursor={block + 1} xLabel="block" yLabel={t("input pixels", "입력 픽셀")}/>
            <p className="hint">{t(
                "Figure 1. A network from the input on the left to the last block on the right. The height of a box shows the size of its maps on a square root scale, with the number of rows above it, and the thickness shows the number of maps on a logarithmic scale. The color shows the share of the block in the cost, from dark blue (small) to yellow (largest). The input plane shows how strongly each pixel influences the central unit of the selected block when all kernels are uniform. The orange square is the receptive field, cut off at the border of the image, and the cyan square has the width 4σ.",
                "그림 1. 왼쪽이 입력, 오른쪽이 마지막 block인 신경망. 상자의 높이는 map의 크기를 제곱근 척도로 나타내고 위의 숫자는 행의 수이다. 두께는 map의 수를 로그 척도로 나타낸다. 색은 block이 전체 비용에서 차지하는 비율이며, 어두운 남색이 작은 값, 노란색이 가장 큰 값이다. 입력 판의 밝기는 모든 kernel이 균일할 때 각 픽셀이 선택한 block의 중앙 unit에 미치는 영향이다. 주황색 사각형은 이미지 경계에서 자른 receptive field이고, 하늘색 사각형은 폭이 4σ이다.")}</p>
        </section>
    )
}

export default ArchitectureLab
