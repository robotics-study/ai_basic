import {useEffect, useRef} from "react"

// running인 동안 화면마다 tick을 한 번 부른다. 긴 계산을 나누어 글 입력과 스크롤을 막지 않는다.
export const useFrames = (running: boolean, tick: () => void) => {
    const latest = useRef(tick)
    latest.current = tick
    useEffect(() => {
        if (!running) return
        const next = () => {
            latest.current()
            frame = requestAnimationFrame(next)
        }
        let frame = requestAnimationFrame(next)
        return () => cancelAnimationFrame(frame)
    }, [running])
}
