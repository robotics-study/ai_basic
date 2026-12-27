import {forward, imageTokens} from "./vlm"
import {softmax, Weights} from "./weights"

export interface Decision {
    dx: number
    dy: number
    close: boolean
    // 세 token 각각에서 고를 수 있었던 행동과 그 확률. 그 슬롯의 후보만으로 softmax한다.
    slots: Array<{names: string[]; probs: Float64Array}>
    tokens: number[]
}

// Each control step decodes x move, y move and gripper, each restricted to the actions of its slot.
export const act = (w: Weights, image: Float64Array, words: string[]): Decision => {
    const vocabulary = w.about.vocabulary as string[]
    const index = (x: string) => vocabulary.indexOf(x)
    const slots = [vocabulary.filter((x) => /^x[+-]\d$/.test(x)), vocabulary.filter((x) => /^y[+-]\d$/.test(x)), ["open", "close"]]
    const seen = imageTokens(w, w, image)
    const tokens = [...words, "?"].map(index)
    const picked = slots.map((names) => {
        const {scores} = forward(w, seen, tokens)
        const last = scores[scores.length - 1]
        const probs = softmax(Float64Array.from(names, (x) => last[index(x)]))
        const best = probs.indexOf(Math.max(...probs))
        tokens.push(index(names[best]))
        return {names, probs, best: names[best]}
    })
    return {
        dx: Number(picked[0].best.slice(1)), dy: Number(picked[1].best.slice(1)), close: picked[2].best === "close",
        slots: picked.map(({names, probs}) => ({names, probs})), tokens,
    }
}
