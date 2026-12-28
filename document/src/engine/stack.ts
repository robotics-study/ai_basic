import {times} from "./rnn"
import {norm, plus} from "./transformer"
import {softmax, Tensor} from "./weights"

export interface Stack {
    stream: Float64Array[][]        // [after block][position], index 0 is the input
    weights: Float64Array[][][]     // [block][head][reader][source], zero where a reader may not look
}

// Pre-LN blocks named prefix + "b0", "b1", ... over all positions at once.
// Every position may read the first `shared` ones, also with the causal mask.
export const stack = (t: Record<string, Tensor>, input: Float64Array[], heads: number, prefix = "", causal = true, shared = 0): Stack => {
    const stream = [input]
    const weights: Float64Array[][][] = []
    let x = input
    const n = x.length
    while (`${prefix}b${weights.length}.q` in t) {
        const b = `${prefix}b${weights.length}`
        const z = x.map((r) => norm(r, t[`${b}.n1.g`], t[`${b}.n1.b`]))
        const [q, k, v] = ["q", "k", "v"].map((m) => z.map((r) => times(t[`${b}.${m}`], r)))
        const d = x[0].length
        const size = d / heads
        const block: Float64Array[][] = Array.from({length: heads}, () => [])
        const read = x.map(() => new Float64Array(d))
        for (let h = 0; h < heads; h++) {
            const from = h * size
            for (let i = 0; i < n; i++) {
                const last = causal ? Math.max(i, shared - 1) : n - 1
                const score = Float64Array.from({length: last + 1}, (_, j) => {
                    let sum = 0
                    for (let c = from; c < from + size; c++) sum += q[i][c] * k[j][c]
                    return sum / Math.sqrt(size)
                })
                const share = new Float64Array(n)
                share.set(softmax(score))
                for (let j = 0; j <= last; j++) for (let c = from; c < from + size; c++) read[i][c] += share[j] * v[j][c]
                block[h].push(share)
            }
        }
        x = x.map((r, i) => {
            const mixed = plus(r, times(t[`${b}.o`], read[i]))
            const hidden = plus(times(t[`${b}.up`], norm(mixed, t[`${b}.n2.g`], t[`${b}.n2.b`])), t[`${b}.up.b`].data).map((u) => Math.max(u, 0))
            return plus(plus(mixed, times(t[`${b}.down`], hidden)), t[`${b}.down.b`].data)
        })
        stream.push(x)
        weights.push(block)
    }
    return {stream, weights}
}
