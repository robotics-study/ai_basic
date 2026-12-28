import * as ad from "./autodiff"

// Expressions typed by the reader, built from the operations of autodiff.ts:
// numbers, x1, x2, x3, + - * /, parentheses, and the functions below.

const FUNCTIONS: Record<string, (a: ad.Node) => ad.Node> = {
    exp: ad.exp, log: ad.log, sin: ad.sin, cos: ad.cos, tanh: ad.tanh, sigmoid: ad.sigmoid, relu: ad.relu,
}
const BINARY = {"+": ad.add, "-": ad.sub, "*": ad.mul, "/": ad.div}
export const FUNCTION_NAMES = Object.keys(FUNCTIONS)
export const MOST_OPERATIONS = 16

export type Problem = {kind: "unexpected"; found: string} | {kind: "end"} | {kind: "long"}

export class ExpressionError extends Error {
    constructor(readonly problem: Problem) {
        super(problem.kind)
    }
}

// Every use of a variable refers to the same leaf, so its adjoint sums all uses.
export const parse = (text: string, inputs: Record<string, ad.Node>): ad.Node => {
    const tokens = text.match(/\d+\.?\d*|\.\d+|[a-z]+\d*|[^\s]/gi) ?? []
    let [at, operations] = [0, 0]
    const fail = (): never => {
        throw new ExpressionError(at < tokens.length ? {kind: "unexpected", found: tokens[at]} : {kind: "end"})
    }
    const count = (node: ad.Node): ad.Node => {
        if (++operations > MOST_OPERATIONS) throw new ExpressionError({kind: "long"})
        return node
    }
    const expect = (token: string) => {
        if (tokens[at] !== token) fail()
        at++
    }
    const factor = (): ad.Node => {
        const token = tokens[at] ?? ""
        if (token === "-") {
            at++
            return count(ad.mul(ad.leaf(-1, "-1"), factor()))
        }
        if (token === "(") {
            at++
            const inner = sum()
            expect(")")
            return inner
        }
        if (/^[\d.]/.test(token) && Number.isFinite(Number(token))) {
            at++
            return ad.leaf(Number(token), token)
        }
        if (Object.hasOwn(inputs, token)) {
            at++
            return inputs[token]
        }
        if (Object.hasOwn(FUNCTIONS, token)) {
            at++
            expect("(")
            const inner = sum()
            expect(")")
            return count(FUNCTIONS[token](inner))
        }
        return fail()
    }
    const chain = (next: () => ad.Node, signs: string): ad.Node => {
        let left = next()
        while (at < tokens.length && signs.includes(tokens[at])) {
            const sign = tokens[at++] as keyof typeof BINARY
            left = count(BINARY[sign](left, next()))
        }
        return left
    }
    const sum = (): ad.Node => chain(() => chain(factor, "*/"), "+-")
    const result = sum()
    if (at < tokens.length) fail()
    return result
}
