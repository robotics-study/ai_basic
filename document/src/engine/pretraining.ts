import {times} from "./rnn"
import {Stack, stack} from "./stack"
import {norm, plus, Position, row, run} from "./transformer"
import {softmax, Weights} from "./weights"

// One transformer, three pretraining objectives: masked words, the next word, corrupted spans.
// The objectives differ in the input, in the targets and in the attention mask. Only the use of
// the trained models is here, the training runs in Python.

export type Kind = "masked" | "causal" | "span"

export const SPECIAL = ["<mask>", "<1>", "<2>", "<3>", "<4>", "<5>"]    // stored after the words
const HEADS = 4

export interface Trace extends Stack {
    scores: Float64Array[]          // [position], over the vocabulary
}

export const forward = ({tensors: t}: Weights, tokens: number[], kind: Kind, shared = 0): Trace => {
    const x = tokens.map((w, i) => plus(row(t.token, w), row(t.position, i)))
    const out = stack(t, x, HEADS, "", kind !== "masked", shared)
    const last = out.stream[out.stream.length - 1]
    return {...out, scores: last.map((v) => plus(times(t.token, norm(v, t["n.g"], t["n.b"])), t.c.data))}
}

// The input that a model of this kind receives for a text with one blank, and the position whose
// output is the prediction for the blank.
export const query = (words: number[], blank: number, kind: Kind, size: number): {tokens: number[]; at: number; shared: number} => {
    if (kind === "masked") return {tokens: words.map((w, i) => (i === blank ? size : w)), at: blank, shared: words.length}
    if (kind === "causal") return {tokens: words.slice(0, blank), at: blank - 1, shared: 0}
    // The blank becomes the first sentinel, and the output starts with the same sentinel.
    return {tokens: [...words.slice(0, blank), size + 1, ...words.slice(blank + 1), size + 1], at: words.length, shared: words.length}
}

// The distribution at one position, restricted to the ordinary words.
export const distribution = (trace: Trace, at: number, size: number): Float64Array => softmax(trace.scores[at].subarray(0, size))

// The same model for the engine of the transformer page, which keeps the positions of a prefix.
const incremental = ({tensors}: Weights): Weights => ({tensors: {...tensors, V: tensors.token}, about: {heads: HEADS}})

// log p(second word, ..., last word | first word) of the causal model. `known` holds the
// positions of a prefix that has been computed before.
export const logLikelihood = (causal: Weights, words: number[], size: number, known: Position[] = []): number => {
    const positions = run(causal, words.slice(0, -1), known)
    return words.slice(1).reduce((sum, next, i) => sum + Math.log(softmax(positions[i].scores.subarray(0, size))[next]), 0)
}

export const ranked = (p: Float64Array): number[] => [...p.keys()].sort((a, b) => p[b] - p[a] || a - b)

// Fill the blank with a causal model by Bayes' rule: p(word | left, right) is proportional to
// p(left, word, right). Only the `count` words most probable after the left context are compared.
// Every step scores one of them, so that a caller can divide the work.
export function* scoring(w: Weights, words: number[], blank: number, size: number, count: number): Generator<number, Array<[number, number]>> {
    const causal = incremental(w)
    const known = run(causal, words.slice(0, blank))
    const candidates = ranked(softmax(known[blank - 1].scores.subarray(0, size))).slice(0, count)
    const scores: number[] = []
    for (const c of candidates) yield scores.push(logLikelihood(causal, words.map((v, i) => (i === blank ? c : v)), size, known))
    const share = softmax(scores)
    return ranked(share).map((i) => [candidates[i], share[i]])
}

// The most probable output of the span model for one blank, up to the closing sentinel.
export const generateSpan = (w: Weights, words: number[], blank: number, size: number, longest: number): number[] => {
    const {tokens, shared} = query(words, blank, "span", size)
    const out: number[] = []
    while (out.length < longest) {
        const {scores} = forward(w, [...tokens, ...out], "span", shared)
        const next = ranked(scores[scores.length - 1])[0]
        if (next >= size) break
        out.push(next)
    }
    return out
}
