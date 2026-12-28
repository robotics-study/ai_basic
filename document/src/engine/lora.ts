import {END, Tokenizer} from "./bpe"
import {svd} from "./generalization"
import {matrix, Matrix} from "./mlp"
import {Tensor, Weights} from "./weights"

// Instruction tuning with low-rank updates of the attention matrices: W' = W + s B A.

export const instruction = (words: string[]): string =>
    `Write one sentence with the words ${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}.`

// The text in front of the answer. The base model has never seen this format.
export const template = (request: string): string => `${END}User: ${request}\nAssistant:`

export const prompt = (tokenizer: Tokenizer, words: string[]): number[] => tokenizer.encode(template(instruction(words)))

// The product B A of the adapter of one matrix.
export const product = (a: Tensor, b: Tensor): Float64Array => {
    const [r, n] = a.shape
    const out = new Float64Array(b.shape[0] * n)
    for (let i = 0; i < b.shape[0]; i++) for (let k = 0; k < r; k++) {
        const v = b.data[i * r + k]
        for (let j = 0; j < n; j++) out[i * n + j] += v * a.data[k * n + j]
    }
    return out
}

// Replace every adapted matrix W by W + scale * B A. The other tensors are shared.
// `prefix` selects one adapter of a file that holds several.
export const merge = (base: Weights, adapter: Weights, prefix: string, scale: number): Weights => {
    const tensors = {...base.tensors}
    for (const [name, a] of Object.entries(adapter.tensors)) {
        if (!name.startsWith(prefix) || !name.endsWith(".A")) continue
        const w = name.slice(prefix.length, -2)
        const update = product(a, adapter.tensors[`${prefix}${w}.B`])
        tensors[w] = {shape: base.tensors[w].shape, data: base.tensors[w].data.map((v, i) => v + scale * update[i])}
    }
    return {tensors, about: base.about}
}

// Singular values of B A. With A' = U S V' the matrix B V S has the same ones and only r columns.
export const singularValues = (a: Tensor, b: Tensor): number[] => {
    const [r, n] = a.shape
    const {s, u}: {s: Float64Array; u: Matrix} = svd(matrix(r, n, a.data))
    const small = matrix(b.shape[0], s.length)
    for (let i = 0; i < b.shape[0]; i++) for (let k = 0; k < s.length; k++) {
        let sum = 0
        for (let j = 0; j < r; j++) sum += b.data[i * r + j] * u.data[k * r + j]
        small.data[i * s.length + k] = sum * s[k]
    }
    return [...svd(small).s].sort((x, y) => y - x)
}

// Which of the requested words occur in the answer as whole words.
export const used = (words: string[], answer: string): boolean[] => {
    const found = answer.toLowerCase().split(/[^a-z]+/)
    return words.map((w) => found.includes(w))
}
