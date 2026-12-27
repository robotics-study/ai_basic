// Byte-pair encoding with merges learned by python/ai/language/bpe.py.
export const END = "<|endoftext|>"
const WORD = / ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s/g
const BASE = ["\n", ...Array.from({length: 95}, (_, i) => String.fromCharCode(32 + i))]
const QUOTES: Record<string, string> = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2014": "-", "\u2013": "-"}

export const clean = (text: string): string => [...text].map((c) => QUOTES[c] ?? c).filter((c) => BASE.includes(c)).join("")

const merge = (symbols: string[], [a, b]: [string, string]): string[] => {
    const out: string[] = []
    for (const s of symbols) {
        // A symbol that was just merged must not serve as the left half again.
        if (out.length && out[out.length - 1] === a && s === b) out[out.length - 1] = a + b
        else out.push(s)
    }
    return out
}

export class Tokenizer {
    readonly vocabulary: string[]
    private readonly rank = new Map<string, number>()
    private readonly index = new Map<string, number>()
    private readonly known = new Map<string, number[]>()

    constructor(private readonly merges: Array<[string, string]>) {
        merges.forEach(([a, b], i) => this.rank.set(`${a}\u0000${b}`, i))
        this.vocabulary = [END, ...BASE, ...merges.map(([a, b]) => a + b)]
        this.vocabulary.forEach((s, i) => this.index.set(s, i))
    }

    // Applies the learned merges in the order in which they were learned.
    word(word: string): number[] {
        const hit = this.known.get(word)
        if (hit) return hit
        let symbols = [...word]
        while (symbols.length > 1) {
            let best = -1
            let bestRank = Infinity
            for (let i = 0; i + 1 < symbols.length; i++) {
                const r = this.rank.get(`${symbols[i]}\u0000${symbols[i + 1]}`) ?? Infinity
                if (r < bestRank) [best, bestRank] = [i, r]
            }
            if (best < 0) break
            symbols = merge(symbols, this.merges[bestRank])
        }
        const out = symbols.map((s) => this.index.get(s)!)
        this.known.set(word, out)
        return out
    }

    encode(text: string): number[] {
        return text.split(END).flatMap((part, i) => [...(i ? [0] : []), ...(clean(part).match(WORD) ?? []).flatMap((w) => this.word(w))])
    }
}
