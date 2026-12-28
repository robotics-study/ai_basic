// n-gram language models: maximum likelihood, add-k, interpolation and Kneser-Ney smoothing.
// Every method except the first two mixes the estimate for a context with the estimate for the
// context without its first word, down to the uniform distribution.

export const END = "<end>"
const UNKNOWN = "<unk>"
const WORD = /<\|endoftext\|>|[a-z]+(?:'[a-z]+)?|[.,!?"]/g
const QUOTES: Record<string, string> = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"}

export type Method = "mle" | "add" | "interpolation" | "kneser-ney"

// Lower-case words and punctuation marks.
export const words = (text: string): string[] =>
    ([...text].map((c) => QUOTES[c] ?? c).join("").toLowerCase().match(WORD) ?? []).map((w) => (w === "<|endoftext|>" ? END : w))

// The unknown word, then the most frequent words. Ties are broken alphabetically.
export const vocabulary = (tokens: string[], size: number): string[] => {
    const counts = new Map<string, number>()
    for (const w of tokens) counts.set(w, (counts.get(w) ?? 0) + 1)
    const ranked = [...counts].sort(([a, m], [b, n]) => n - m || (a < b ? -1 : 1))
    return [UNKNOWN, ...ranked.slice(0, size - 1).map(([w]) => w)]
}

export const encode = (tokens: string[], known: string[]): number[] => {
    const index = new Map(known.map((w, i) => [w, i]))
    return tokens.map((w) => index.get(w) ?? 0)
}

const key = (gram: number[]): string => gram.join(" ")

const add = (counts: Map<string, number>, name: string, n: number) => void counts.set(name, (counts.get(name) ?? 0) + n)

// Counts of the n-grams of one order, grouped by the context, the first n - 1 words.
class Level {
    readonly counts = new Map<string, number>()
    readonly total = new Map<string, number>()      // sum of the counts after each context
    readonly distinct = new Map<string, number>()   // number of different words after each context

    constructor(grams: number[][]) {
        for (const gram of grams) add(this.counts, key(gram), 1)
        for (const [name, n] of this.counts) {
            const context = name.split(" ").slice(0, -1).join(" ")
            add(this.total, context, n)
            add(this.distinct, context, 1)
        }
    }
}

export class NGram {
    readonly raw: Level[]
    readonly preceded: Level[]      // counts of the different words that precede an n-gram

    constructor(tokens: number[], readonly order: number, readonly size: number) {
        this.raw = Array.from({length: order}, (_, n) =>
            new Level(tokens.slice(n).map((_, i) => tokens.slice(i, i + n + 1))))
        this.preceded = this.raw.slice(1).map((higher) =>
            new Level([...higher.counts.keys()].map((name) => name.split(" ").slice(1).map(Number))))
    }

    // p(word | context) for a context of order - 1 words. `value` is k of add-k, the weight of
    // the higher order, or the discount. An unseen context has no maximum-likelihood estimate and
    // is given probability 0.
    probability(context: number[], word: number, method: Method, value: number): number {
        if (method === "mle" || method === "add") {
            const level = this.raw[this.order - 1]
            const k = method === "add" ? value : 0
            const total = (level.total.get(key(context)) ?? 0) + k * this.size
            return total ? ((level.counts.get(key([...context, word])) ?? 0) + k) / total : 0
        }
        let p = 1 / this.size
        for (let n = 1; n <= this.order; n++) {
            const seen = context.slice(this.order - n)
            const level = (method === "kneser-ney" && n < this.order ? this.preceded : this.raw)[n - 1]
            const total = level.total.get(key(seen))
            if (!total) break       // a longer context has not occurred either
            const count = level.counts.get(key([...seen, word])) ?? 0
            p = method === "interpolation"
                ? value * count / total + (1 - value) * p
                : Math.max(count - value, 0) / total + value * level.distinct.get(key(seen))! / total * p
        }
        return p
    }

    // Over every word that has a complete context. Infinite if any probability is 0.
    perplexity(tokens: number[], method: Method, value = 0): number {
        const n = tokens.length - this.order + 1
        let loss = 0
        for (let i = 0; i < n; i++) loss -= Math.log(this.probability(tokens.slice(i, i + this.order - 1), tokens[i + this.order - 1], method, value))
        return Math.exp(loss / n)
    }
}
