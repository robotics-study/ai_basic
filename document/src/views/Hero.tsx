import {useEffect, useMemo, useState} from "react"
import {forward} from "../engine/cnn"
import {Weights} from "../engine/weights"
import {useWeights} from "../ui/useWeights"
import {SAMPLES, strongest} from "./CnnLab"
import CnnView from "./CnnView"

const SECONDS = 2.5

// 홈의 그림. 숫자 예시를 차례로 넣고 모든 layer를 다시 계산한다.
const Digits = ({weights}: {weights: Weights}) => {
    const [digit, setDigit] = useState(2)
    useEffect(() => {
        if (matchMedia("(prefers-reduced-motion: reduce)").matches) return
        const timer = setInterval(() => setDigit((d) => (d + 1) % SAMPLES.length), 1000 * SECONDS)
        return () => clearInterval(timer)
    }, [])
    const trace = useMemo(() => forward(weights, SAMPLES[digit]), [weights, digit])
    const [unit, setUnit] = useState(() => strongest(trace))
    return <CnnView trace={trace} unit={unit} onPick={setUnit}/>
}

const Hero = () => {
    const {weights} = useWeights("digits_cnn")
    return weights ? <Digits weights={weights}/> : <div className="stage"/>
}

export default Hero
