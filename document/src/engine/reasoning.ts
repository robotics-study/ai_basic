import {Rng} from "./rng"
import {Position, run} from "./transformer"
import {softmax, Weights} from "./weights"

// Addition with and without intermediate tokens, and what repeated sampling adds.
//     direct       48215+17390=065605.
//     scratchpad   48215+17390=5+0+0=05,1+9+0=10,2+3+1=06,8+7+0=15,4+1+1=06,065605.

export const ALPHABET = "0123456789+=,."
export const DIGITS = 5
export type Format = "direct" | "scratchpad"

const pad = (v: number, n: number): string => String(v).padStart(n, "0")
const digit = (v: number, i: number): number => Math.floor(v / 10 ** i) % 10

export const prompt = (a: number, b: number): string => `${pad(a, DIGITS)}+${pad(b, DIGITS)}=`

// The column additions, lowest digit first.
export const steps = (a: number, b: number): string[] => {
    let carry = 0
    return Array.from({length: DIGITS}, (_, i) => {
        const [x, y] = [digit(a, i), digit(b, i)]
        const total = x + y + carry
        const text = `${x}+${y}+${carry}=${pad(total, 2)}`
        carry = Math.floor(total / 10)
        return text
    })
}

export const solution = (a: number, b: number, kind: Format): string => {
    const answer = `${pad(a + b, DIGITS + 1)}.`
    return kind === "direct" ? answer : [...steps(a, b), answer].join(",")
}

export const encode = (text: string): number[] => [...text].map((c) => ALPHABET.indexOf(c))

// The number after the last comma or equals sign, or null if the text has no answer.
export const answer = (text: string): number | null => {
    const last = text.replace(/\.$/, "").split(/[,=]/).pop() ?? ""
    return new RegExp(`^\\d{${DIGITS + 1}}$`).test(last) ? Number(last) : null
}

// Largest number of consecutive columns that hand on a carry.
export const carryChain = (a: number, b: number): number => {
    let [longest, length, carry] = [0, 0, 0]
    for (let i = 0; i < DIGITS; i++) {
        carry = Number(digit(a, i) + digit(b, i) + carry >= 10)
        length = carry ? length + 1 : 0
        longest = Math.max(longest, length)
    }
    return longest
}

// The index at which the cumulative distribution exceeds u.
export const pick = (p: Float64Array, u: number): number => {
    let total = 0
    for (let i = 0; i < p.length; i++) if ((total += p[i]) > u) return i
    return p.length - 1
}

export interface Completion {
    text: string
    probabilities: number[]         // that the model gave to each written character
}

// Write the missing characters. Temperature 0 always takes the most probable one. `known` holds
// the positions of the given text, so that several samples of one problem share them.
export const complete = (w: Weights, text: string, kind: Format, temperature: number, rng: Rng, known: Position[] = []): Completion => {
    const length = prompt(0, 0).length + solution(0, 0, kind).length
    let positions = known
    let written = ""
    const probabilities: number[] = []
    while (text.length + written.length < length) {
        positions = run(w, encode(text + written), positions)
        const scores = positions[positions.length - 1].scores
        const p = softmax(scores)
        const chosen = temperature ? pick(softmax(scores.map((z) => z / temperature)), rng.uniform()) : p.indexOf(Math.max(...p))
        probabilities.push(p[chosen])
        written += ALPHABET[chosen]
    }
    return {text: written, probabilities}
}

// Probability that at least one of n independent samples is right.
export const bestOf = (p: number, n: number): number => 1 - (1 - p) ** n

// Probability that more than half of n samples are right, for an odd n.
export const majority = (p: number, n: number): number => {
    let [sum, choose] = [0, 1]
    for (let k = 0; k <= n; k++) {
        if (k > n / 2) sum += choose * p ** k * (1 - p) ** (n - k)
        choose *= (n - k) / (k + 1)
    }
    return sum
}

// Probability of a right answer with an imperfect verifier. The first accepted sample is
// returned. If all n are rejected, the last one is returned.
export const verified = (p: number, n: number, acceptRight: number, acceptWrong: number): number => {
    const accepted = p * acceptRight + (1 - p) * acceptWrong
    if (accepted === 0) return p
    const none = (1 - accepted) ** n
    const rejectedRight = accepted < 1 ? p * (1 - acceptRight) / (1 - accepted) : 0
    return (1 - none) * p * acceptRight / accepted + none * rejectedRight
}

// The most frequent answer. Of equally frequent answers the one seen first wins.
export const vote = (answers: Array<number | null>): number | null => {
    const counts = new Map<number, number>()
    for (const a of answers) if (a !== null) counts.set(a, (counts.get(a) ?? 0) + 1)
    return [...counts].reduce<[number | null, number]>((best, now) => (now[1] > best[1] ? now : best), [null, 0])[0]
}
