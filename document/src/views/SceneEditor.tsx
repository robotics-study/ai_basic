import {useEffect, useRef} from "react"
import {CELLS, COLORS, render, SceneObject, SHAPES, SIZE} from "../engine/scenes"
import {useTr} from "../i18n"

export const START: SceneObject[] = [{cell: 0, color: "red", shape: "circle"}, {cell: 3, color: "blue", shape: "square"}]

// Python의 random_scene과 같은 분포. 한 칸에 하나씩 1~3개.
export const randomScene = (): SceneObject[] => {
    const pick = <T,>(xs: T[]) => xs[Math.floor(Math.random() * xs.length)]
    const cells = [0, 1, 2, 3].sort(() => Math.random() - 0.5).slice(0, 1 + Math.floor(Math.random() * 3)).sort()
    return cells.map((cell) => ({cell, color: pick(Object.keys(COLORS)), shape: pick(SHAPES)}))
}

export const Picture = ({image, size = 160}: {image: Float64Array; size?: number}) => {
    const canvas = useRef<HTMLCanvasElement>(null)
    useEffect(() => {
        const ctx = canvas.current?.getContext("2d")
        if (!ctx) return
        const data = ctx.createImageData(SIZE, SIZE)
        for (let i = 0; i < SIZE * SIZE; i++) {
            for (let c = 0; c < 3; c++) data.data[4 * i + c] = Math.round(255 * image[c * SIZE * SIZE + i])
            data.data[4 * i + 3] = 255
        }
        ctx.putImageData(data, 0, 0)
    }, [image])
    return <canvas ref={canvas} width={SIZE} height={SIZE} className="picture" style={{width: size, height: size}}/>
}

interface SceneEditorProps {
    scene: SceneObject[]
    cell: number
    onCell: (cell: number) => void
    onChange: (scene: SceneObject[]) => void
}

// 칸을 고른 뒤 색과 도형을 정한다. 장면에는 물체가 적어도 하나 있다.
const SceneEditor = ({scene, cell, onCell, onChange}: SceneEditorProps) => {
    const t = useTr()
    const here = scene.find((o) => o.cell === cell)
    const set = (change: Partial<SceneObject> | null) => {
        const rest = scene.filter((o) => o.cell !== cell)
        if (change === null) {
            if (rest.length) onChange(rest)
            return
        }
        onChange([...rest, {cell, color: "red", shape: "circle", ...here, ...change}].sort((a, b) => a.cell - b.cell))
    }
    return (
        <div className="scene-editor">
            <div className="cells" role="group" aria-label={t("Cells", "칸")}>
                {CELLS.map((name, i) => (
                    <button key={name} className={i === cell ? "on" : undefined} onClick={() => onCell(i)}>
                        {name}<br/><small>{scene.find((o) => o.cell === i) ? `${scene.find((o) => o.cell === i)?.color} ${scene.find((o) => o.cell === i)?.shape}` : "–"}</small>
                    </button>
                ))}
            </div>
            <div>
                <div className="row">
                    {Object.keys(COLORS).map((c) => (
                        <button key={c} className={here?.color === c ? "chip on" : "chip"} onClick={() => set({color: c})}>{c}</button>
                    ))}
                </div>
                <div className="row">
                    {SHAPES.map((s) => (
                        <button key={s} className={here?.shape === s ? "chip on" : "chip"} onClick={() => set({shape: s})}>{s}</button>
                    ))}
                    <button className="chip" disabled={!here || scene.length === 1} onClick={() => set(null)}>{t("empty", "비우기")}</button>
                </div>
                <div className="row">
                    <button className="chip" onClick={() => onChange(randomScene())}>{t("Random scene", "무작위 장면")}</button>
                </div>
            </div>
            <Picture image={render(scene)}/>
        </div>
    )
}

export default SceneEditor
