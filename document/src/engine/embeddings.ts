import {Weights} from "./weights"

// Word vectors: nearest neighbors, analogies and the projection to the directions of largest
// variance. The training runs in Python only.

const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
    let sum = 0
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i]
    return sum
}

const unit = (v: Float64Array): Float64Array => {
    const norm = Math.sqrt(dot(v, v))
    return v.map((x) => x / norm)
}

export class Vectors {
    readonly names: string[]
    readonly rows: Float64Array[]           // unit vectors
    readonly points: Float64Array[]         // coordinates along the three axes
    private readonly index: Map<string, number>

    constructor({tensors: {words, mean, axes}, about}: Weights) {
        const [n, width] = words.shape
        this.names = about.vocabulary as string[]
        // The stored rows have length 1 up to the rounding to int8.
        this.rows = Array.from({length: n}, (_, i) => unit(Float64Array.from(words.data.subarray(i * width, (i + 1) * width))))
        this.points = this.rows.map((v) => Float64Array.from({length: axes.shape[0]}, (_, a) =>
            dot(v.map((x, d) => x - mean.data[d]), axes.data.subarray(a * width, (a + 1) * width))))
        this.index = new Map(this.names.map((w, i) => [w, i]))
    }

    find(word: string): number {
        return this.index.get(word.trim().toLowerCase()) ?? -1
    }

    // Rows with the largest cosine similarity to the query.
    nearest(query: Float64Array, count: number, skip: number[] = []): Array<[number, number]> {
        const q = unit(query)
        return this.rows.map((v, i): [number, number] => [i, dot(v, q)])
            .filter(([i]) => !skip.includes(i)).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, count)
    }

    // The vector b - a + c for "a is to b as c is to ?".
    analogy(a: number, b: number, c: number): Float64Array {
        return this.rows[b].map((v, d) => v - this.rows[a][d] + this.rows[c][d])
    }
}
