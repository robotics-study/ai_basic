import {useTr} from "../i18n"

export interface LagSeries {
    name: string
    color: string
    values: number[]       // values[k]는 k글자 전 상태에 대한 gradient norm. values[0]으로 나눈 값
}

const [W, H, L, B] = [620, 230, 52, 34]
const FLOOR = -5           // 10^-5보다 작은 값은 바닥에 그린다

// 세로축이 로그인 꺾은선. 값이 지수적으로 줄면 직선으로 보인다.
const LagChart = ({series}: {series: LagSeries[]}) => {
    const t = useTr()
    const last = Math.max(...series.map((s) => s.values.length)) - 1
    const x = (k: number) => L + k / Math.max(last, 1) * (W - L - 12)
    const y = (v: number) => 12 + Math.max(Math.log10(Math.max(v, 1e-12)), FLOOR) / FLOOR * (H - B - 12)
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * last))
    return (
        <figure className="chart">
            <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t("Gradient norm against distance, divided by its value at the last step", "거리에 따른 gradient norm. 마지막 step의 값으로 나눔")}>
                {[0, -1, -2, -3, -4, -5].map((e) => (
                    <g key={e}>
                        <line x1={L} x2={W - 12} y1={y(10 ** e)} y2={y(10 ** e)} className="grid"/>
                        <text x={L - 8} y={y(10 ** e) + 4} textAnchor="end">{e === 0 ? "1" : `1e${e}`}</text>
                    </g>
                ))}
                {[...new Set(ticks)].map((k) => <text key={k} x={x(k)} y={H - 16} textAnchor="middle">{k}</text>)}
                <text x={(W + L) / 2} y={H - 1} textAnchor="middle">{t("distance (characters)", "거리(글자 수)")}</text>
                {series.map((s) => (
                    <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2.2"
                              points={s.values.map((v, k) => `${x(k)},${y(v)}`).join(" ")}/>
                ))}
            </svg>
            <figcaption>{series.map((s) => (
                <span key={s.name}><i style={{background: s.color}}/>{s.name}</span>
            ))}</figcaption>
        </figure>
    )
}

export default LagChart
