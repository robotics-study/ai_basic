import {PointerEvent, useCallback, useEffect, useRef, useState} from "react"
import {useTr} from "../i18n"

const SIZE = 280
const BLANK: number[] = Array(784).fill(0)

// 그릴 때마다 픽셀을 읽으므로 캔버스를 CPU 쪽에 두게 한다.
const pen = (canvas: HTMLCanvasElement | null) => canvas?.getContext("2d", {willReadFrequently: true}) ?? null

// 그린 그림을 MNIST와 같은 방식으로 맞춘다. 긴 변을 20픽셀로 줄이고 무게중심을 28x28의 가운데에 둔다.
const normalise = (source: HTMLCanvasElement): number[] | null => {
    const ctx = pen(source)
    if (!ctx) return null
    const {data} = ctx.getImageData(0, 0, SIZE, SIZE)
    let [x0, y0, x1, y1, mass, mx, my] = [SIZE, SIZE, -1, -1, 0, 0, 0]
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
        const v = data[(y * SIZE + x) * 4 + 3]
        if (v < 20) continue
        x0 = Math.min(x0, x)
        x1 = Math.max(x1, x)
        y0 = Math.min(y0, y)
        y1 = Math.max(y1, y)
        mass += v
        mx += v * x
        my += v * y
    }
    if (!mass) return null
    const scale = 20 / Math.max(x1 - x0 + 1, y1 - y0 + 1)
    const small = document.createElement("canvas")
    small.width = small.height = 28
    const out = pen(small)
    if (!out) return null
    out.imageSmoothingQuality = "high"
    out.setTransform(scale, 0, 0, scale, 14 - scale * mx / mass, 14 - scale * my / mass)
    out.drawImage(source, 0, 0)
    const pixels = out.getImageData(0, 0, 28, 28).data
    return Array.from({length: 784}, (_, i) => pixels[i * 4 + 3] / 255)
}

const DigitPad = ({image, onDraw}: {image: number[]; onDraw: (pixels: number[]) => void}) => {
    const t = useTr()
    const canvas = useRef<HTMLCanvasElement>(null)
    const last = useRef<[number, number] | null>(null)
    const drawn = useRef<number[] | null>(null)
    const [erasing, setErasing] = useState(false)

    const clear = useCallback(() => pen(canvas.current)?.clearRect(0, 0, SIZE, SIZE), [])

    // 예시를 고르면 그 그림을 판에 옮긴다. 직접 그린 그림은 건드리지 않는다.
    useEffect(() => {
        const ctx = pen(canvas.current)
        if (!ctx || drawn.current === image) return
        clear()
        ctx.fillStyle = "#fff"
        image.forEach((v, i) => {
            ctx.globalAlpha = v
            ctx.fillRect(i % 28 * 10, Math.floor(i / 28) * 10, 10, 10)
        })
        ctx.globalAlpha = 1
    }, [image, clear])

    const show = (pixels: number[]) => {
        drawn.current = pixels
        onDraw(pixels)
    }
    const point = (e: PointerEvent<HTMLCanvasElement>): [number, number] => {
        const r = e.currentTarget.getBoundingClientRect()
        return [(e.clientX - r.left) / r.width * SIZE, (e.clientY - r.top) / r.height * SIZE]
    }
    const start = (e: PointerEvent<HTMLCanvasElement>) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        // 예시 위에 그리면 새로 시작하고, 지우개는 예시의 일부만 지운다.
        if (drawn.current !== image && !erasing) clear()
        last.current = point(e)
        move(e)
    }
    const move = (e: PointerEvent<HTMLCanvasElement>) => {
        const ctx = pen(canvas.current)
        if (!last.current || !ctx || !canvas.current) return
        const next = point(e)
        ctx.globalCompositeOperation = erasing ? "destination-out" : "source-over"
        ctx.strokeStyle = "#fff"
        ctx.lineWidth = 24
        ctx.lineCap = "round"
        ctx.beginPath()
        ctx.moveTo(...last.current)
        ctx.lineTo(next[0] + 0.01, next[1])
        ctx.stroke()
        ctx.globalCompositeOperation = "source-over"
        last.current = next
        show(normalise(canvas.current) ?? BLANK)
    }
    const stop = () => {
        last.current = null
    }
    return (
        <>
            <canvas ref={canvas} width={SIZE} height={SIZE} className="pad" onPointerDown={start} onPointerMove={move}
                    onPointerUp={stop} onPointerCancel={stop} aria-label={t("Draw a digit here", "여기에 숫자를 그리세요")}/>
            <div className="row">
                <button className={erasing ? "chip" : "chip on"} aria-pressed={!erasing} onClick={() => setErasing(false)}>{t("Pen", "펜")}</button>
                <button className={erasing ? "chip on" : "chip"} aria-pressed={erasing} onClick={() => setErasing(true)}>{t("Eraser", "지우개")}</button>
                <button className="chip" onClick={() => {
                    clear()
                    setErasing(false)
                    show(BLANK)
                }}>{t("Clear", "모두 지우기")}</button>
            </div>
        </>
    )
}

export default DigitPad
