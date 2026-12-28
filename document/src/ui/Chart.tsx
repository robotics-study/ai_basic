import {PointerEvent, useState} from "react"
import {scientific} from "./numbers"

export interface Line {
    name: string
    color: string
    values: number[]            // x와 같은 순서. 유한하지 않은 값은 그리지 않는다.
    dashed?: boolean
}

interface ChartProps {
    x: number[]
    lines: Line[]
    xLabel: string
    yLabel: string
    logX?: boolean
    logY?: boolean
    range: [number, number]     // 세로축의 범위. 벗어난 값은 가장자리에 그린다.
    cursor?: number             // 세로선을 그릴 x
}

const [W, H, LEFT, RIGHT, TOP, BOTTOM] = [620, 230, 52, 14, 12, 42]

const nice = (span: number): number => {
    const power = 10 ** Math.floor(Math.log10(span))
    return power * ([1, 2, 5, 10].find((m) => m * power >= span) ?? 10)
}

const show = (v: number): string => (v === 0 ? "0" : Math.abs(v) < 1e-2 || Math.abs(v) >= 1e4 ? scientific(v).replace(/^1\.0·/, "") : String(Number(v.toPrecision(3))))

// 로그 축의 눈금은 10의 거듭제곱, 선형 축의 눈금은 1, 2, 5의 배수이다.
const ticks = (low: number, high: number, log: boolean, count: number): number[] => {
    const [a, b] = log ? [Math.log10(low), Math.log10(high)] : [low, high]
    const step = log ? Math.max(1, Math.ceil((b - a) / count)) : nice(Math.max(b - a, 1e-9) / count)
    const first = Math.ceil(a / step - 1e-9)
    return Array.from({length: Math.floor(b / step + 1e-9) - first + 1}, (_, i) => (first + i) * step).map((v) => (log ? 10 ** v : v))
}

// 같은 축에 그린 꺾은선 그래프. 포인터를 올리면 그 위치의 값을 읽는다.
const Chart = ({x, lines, xLabel, yLabel, logX = false, logY = false, range, cursor}: ChartProps) => {
    const [hover, setHover] = useState<number | null>(null)
    const [first, last] = [x[0] ?? 0, x[x.length - 1] ?? 1]
    const scale = (v: number, [low, high]: [number, number], log: boolean) => {
        const f = (u: number) => (log ? Math.log10(Math.max(u, 1e-300)) : u)
        return (f(Math.min(Math.max(v, low), high)) - f(low)) / Math.max(f(high) - f(low), 1e-12)
    }
    const px = (v: number) => LEFT + scale(v, [first, last], logX) * (W - LEFT - RIGHT)
    const py = (v: number) => TOP + (1 - scale(v, range, logY)) * (H - TOP - BOTTOM)
    const nearest = (at: number) => x.reduce((best, v, i) => (Math.abs(px(v) - at) < Math.abs(px(x[best]) - at) ? i : best), 0)
    const read = (e: PointerEvent<SVGSVGElement>) => {
        const box = e.currentTarget.getBoundingClientRect()
        setHover(nearest((e.clientX - box.left) / box.width * W))
    }
    // 그래프가 짧아지면 전에 가리키던 위치가 없을 수 있다.
    const spot = hover !== null && hover < x.length ? hover : cursor === undefined ? null : nearest(px(cursor))
    return (
        <figure className="chart plot">
            <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel}, ${xLabel}`} onPointerMove={read} onPointerLeave={() => setHover(null)}>
                {ticks(...range, logY, 5).map((v) => (
                    <g key={v}>
                        <line x1={LEFT} x2={W - RIGHT} y1={py(v)} y2={py(v)} className="grid"/>
                        <text x={LEFT - 8} y={py(v) + 4} textAnchor="end">{logY ? `1e${Math.round(Math.log10(v))}` : show(v)}</text>
                    </g>
                ))}
                {x.length > 1 && ticks(first, last, logX, 6).map((v) => <text key={v} x={px(v)} y={H - 24} textAnchor="middle">{show(v)}</text>)}
                <text x={(W + LEFT) / 2} y={H - 4} textAnchor="middle">{xLabel}</text>
                {spot !== null && <line x1={px(x[spot])} x2={px(x[spot])} y1={TOP} y2={H - BOTTOM} className="grid" strokeWidth="2"/>}
                {lines.map((s) => (
                    <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2.2" strokeLinejoin="round" strokeDasharray={s.dashed ? "6 5" : undefined}
                              points={s.values.flatMap((v, i) => (Number.isFinite(v) && i < x.length ? [`${px(x[i]).toFixed(1)},${py(v).toFixed(1)}`] : [])).join(" ")}/>
                ))}
                {spot !== null && lines.filter((s) => Number.isFinite(s.values[spot])).map((s) => (
                    <circle key={s.name} cx={px(x[spot])} cy={py(s.values[spot])} r="4" fill={s.color}/>
                ))}
            </svg>
            <figcaption>
                <span>{yLabel}{spot !== null && ` · ${show(x[spot])}`}</span>
                {lines.map((s) => (
                    <span key={s.name}><i style={{background: s.color}}/>{s.name}{spot !== null && Number.isFinite(s.values[spot]) && ` ${show(s.values[spot])}`}</span>
                ))}
            </figcaption>
        </figure>
    )
}

export default Chart
