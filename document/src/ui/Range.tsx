import {ReactNode} from "react"

interface RangeProps {
    name: string                // 화면 낭독기가 읽는 이름
    value: number
    range: [number, number, number]     // 최소, 최대, 간격
    onChange: (v: number) => void
    children: ReactNode         // 막대 앞에 적는 값
}

// 값과 함께 적은 슬라이더
const Range = ({name, value, range: [min, max, step], onChange, children}: RangeProps) => (
    <label className="range">
        <span>{children}</span>
        <input type="range" min={min} max={max} step={step} value={value} aria-label={name} onChange={(e) => onChange(Number(e.target.value))}/>
    </label>
)

export default Range
