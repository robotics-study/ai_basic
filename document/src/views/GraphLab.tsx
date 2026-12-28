import {useCallback, useEffect, useMemo, useState} from "react"
import {adjoints, evaluationOrder, leaf, Node, tangents} from "../engine/autodiff"
import {ExpressionError, FUNCTION_NAMES, MOST_OPERATIONS, parse} from "../engine/expression"
import {matrix} from "../engine/mlp"
import {useTr} from "../i18n"
import {M} from "../ui/math"
import GraphView, {GraphEdge, GraphNode} from "./GraphView"
import {scientific, scientificTex} from "../ui/numbers"

const NAMES = ["x1", "x2", "x3"]
const PRESETS = ["x1 * tanh(x1 * x2 + x2)", "log(1 + exp(-x3 * (x1 * x2 + 0.5)))", "relu(x1 + x2) - 2 * relu(x1 + x2 - 1)", "sin(x1 * x1) / x2"]
const SIGN: Record<string, string> = {add: "+", sub: "−", mul: "×", div: "/"}
const ONE = matrix(1, 1, [1])
type Mode = "reverse" | "x1" | "x2" | "x3"

const show = (v: number, exponent = scientific) => (v !== 0 && (Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3) ? exponent(v) : v.toFixed(3))

interface Graph {
    order: Node[]
    inputs: Record<string, Node>
}

const read = (text: string, values: number[]): Graph | ExpressionError => {
    const inputs = Object.fromEntries(NAMES.map((name, i) => [name, leaf(values[i], name)]))
    try {
        return {order: evaluationOrder(parse(text, inputs)), inputs}
    } catch (e) {
        if (e instanceof ExpressionError) return e
        throw e
    }
}

const GraphLab = () => {
    const t = useTr()
    const [text, setText] = useState(PRESETS[0])
    const [valid, setValid] = useState(PRESETS[0])          // 마지막으로 읽을 수 있었던 식
    const [values, setValues] = useState([1, 0.5, 1])
    const [mode, setMode] = useState<Mode>("reverse")
    const [step, setStep] = useState(Infinity)
    const attempt = useMemo(() => read(text, values), [text, values])
    const graph = useMemo(() => {
        const g = attempt instanceof ExpressionError ? read(valid, values) : attempt
        if (g instanceof ExpressionError) throw g
        return g
    }, [attempt, valid, values])
    const {order, inputs} = graph
    const used = NAMES.filter((name) => order.includes(inputs[name]))
    const chosen: Mode = mode === "reverse" || used.includes(mode) ? mode : "reverse"
    // 정의되지 않는 연산이 있으면 그 연산의 이름을 알리고 미분을 보이지 않는다.
    const broken = order.find((n) => !Number.isFinite(n.value.data[0]))
    const derivative = useMemo(() => {
        const output = order[order.length - 1]
        return chosen === "reverse" ? adjoints(output) : tangents(output, new Map([[inputs[chosen], ONE]]))
    }, [order, inputs, chosen])
    const finite = !broken && [...derivative.values()].every((d) => Number.isFinite(d.data[0]))

    const n = order.length
    const last = broken ? order.indexOf(broken) : finite ? 2 * n : n
    const now = Math.min(step, last)
    // now번째까지 끝났다. 앞의 n번은 값, 뒤의 n번은 미분을 계산한다.
    const rank = (i: number) => (chosen === "reverse" ? n - 1 - i : i)
    const active = now === 0 ? -1 : now <= n ? now - 1 : rank(now - n - 1)
    const title = (i: number): string => {
        const node = order[i]
        if (!node.parents.length) return node.name
        const args = node.parents.map((p) => name(order.indexOf(p)))
        return SIGN[node.name] ? args.join(` ${SIGN[node.name]} `) : `${node.name} ${args[0]}`
    }
    // 본문의 trace와 같이 연산에만 1부터 번호를 붙인다.
    const number = order.map((node, i) => (node.parents.length ? order.slice(0, i + 1).filter((o) => o.parents.length).length : 0))
    const name = (i: number): string => (order[i].parents.length ? `v${number[i]}` : order[i].name)

    const picture = useMemo(() => {
        const depth: number[] = []
        order.forEach((node, i) => {
            depth[i] = node.parents.length ? 1 + Math.max(...node.parents.map((p) => depth[order.indexOf(p)])) : 0
        })
        // 상수는 그것을 읽는 첫 연산의 바로 앞에 두어 입력과 구별한다.
        order.forEach((node, i) => {
            if (node.parents.length || NAMES.includes(node.name)) return
            // 식이 상수 하나이면 그것을 읽는 연산이 없다.
            const readers = order.flatMap((child, j) => (child.parents.includes(node) ? [depth[j]] : []))
            depth[i] = readers.length ? Math.max(0, Math.min(...readers) - 1) : 0
        })
        const nodes = order.map((node, i): GraphNode => ({
            title: node.parents.length ? `${name(i)}: ${SIGN[node.name] ?? node.name}` : node.name,
            value: now > i ? show(node.value.data[0]) : null,
            derivative: now > n + rank(i) && (node.parents.length || NAMES.includes(node.name)) ? show(derivative.get(node)!.data[0]) : null,
            kind: node.parents.length ? "operation" : NAMES.includes(node.name) ? "input" : "constant",
            depth: depth[i], active: i === active, parents: node.parents.map((p) => order.indexOf(p)),
        }))
        const edges = order.flatMap((node, i) => node.parents.map((p, k): GraphEdge => {
            const from = order.indexOf(p)
            const partial = finite ? node.pull(ONE)[k].data[0] : NaN
            const [flow, ready] = chosen === "reverse"
                ? [derivative.get(node)!.data[0] * partial, now > n + rank(i)]
                : [derivative.get(p)!.data[0] * partial, now > n + rank(i)]
            // 지금 계산하는 값이 읽는 edge. Reverse sweep은 노드에서 나가는 edge를 읽는다.
            const moving = active >= 0 && (now > n && chosen === "reverse" ? from === active : i === active)
            return {from, to: i, text: finite && ready ? show(flow) : null, active: moving}
        }))
        return {nodes, edges, layout: valid}
    }, [order, derivative, now, chosen, finite, valid])

    const pick = useCallback((i: number) => setStep(finite ? n + rank(i) + 1 : i + 1), [finite, n, chosen])
    useEffect(() => {
        if (!(attempt instanceof ExpressionError)) setValid(text)
    }, [attempt, text])

    const bar = (i: number) => (order[i].parents.length ? `\\bar v_{${number[i]}}` : `\\bar ${order[i].name.replace(/x(\d)/, "x_$1")}`)
    const dot = (i: number) => (order[i].parents.length ? `\\dot v_{${number[i]}}` : `\\dot ${order[i].name.replace(/x(\d)/, "x_$1")}`)
    const plain = (i: number) => (order[i].parents.length ? `v_{${number[i]}}` : order[i].name.replace(/x(\d)/, "x_$1"))
    const result = (v: number) => show(v, scientificTex)
    const p = (v: number) => (v < 0 ? `(${result(v)})` : result(v))
    const formula = (): string => {
        if (active < 0) return "\\text{ }"
        const node = order[active]
        if (now <= n) return `${plain(active)} = ${result(node.value.data[0])}`
        const own = result(derivative.get(node)!.data[0])
        if (chosen !== "reverse") {
            if (!node.parents.length) return `${dot(active)} = ${own}`
            const parts = node.parents.map((q, k) => ({q: order.indexOf(q), d: node.pull(ONE)[k].data[0]}))
            return `${dot(active)} = ${parts.map(({q}) => `\\frac{\\partial ${plain(active)}}{\\partial ${plain(q)}} ${dot(q)}`).join(" + ")} = ${parts.map(({q, d}) => `${p(d)} \\cdot ${p(derivative.get(order[q])!.data[0])}`).join(" + ")} = ${own}`
        }
        const uses = order.flatMap((child, j) => child.parents.flatMap((q, k) => (q === node ? [{j, d: child.pull(ONE)[k].data[0]}] : [])))
        if (!uses.length) return `${bar(active)} = 1`
        return `${bar(active)} = ${uses.map(({j}) => `${bar(j)} \\frac{\\partial ${plain(j)}}{\\partial ${plain(active)}}`).join(" + ")} = ${uses.map(({j, d}) => `${p(derivative.get(order[j])!.data[0])} \\cdot ${p(d)}`).join(" + ")} = ${own}`
    }
    const problem = attempt instanceof ExpressionError ? attempt.problem : null
    return (
        <section className="lab">
            <label className="hint" htmlFor="expression">{t(
                `Expression in x1, x2, x3 with + − * /, parentheses and ${FUNCTION_NAMES.join(", ")}`,
                `x1, x2, x3와 + − * /, 괄호, ${FUNCTION_NAMES.join(", ")}로 쓴 식`)}</label>
            <input id="expression" className="command" value={text} spellCheck={false} autoCapitalize="none" autoComplete="off"
                   onChange={(e) => setText(e.target.value)}/>
            <div className="row">
                {PRESETS.map((preset) => <button key={preset} className={preset === text ? "chip on" : "chip"} onClick={() => setText(preset)}>{preset}</button>)}
            </div>
            <p className="hint" role="status">{problem === null ? t("The graph shows this expression.", "그림은 이 식의 graph이다.")
                : problem.kind === "unexpected" ? t(`Unexpected “${problem.found}”. The last valid expression is shown.`, `“${problem.found}”을(를) 해석할 수 없다. 마지막으로 올바르게 입력한 식을 표시한다.`)
                    : problem.kind === "end" ? t("The expression is incomplete. The last valid expression is shown.", "식이 완성되지 않았다. 마지막으로 올바르게 입력한 식을 표시한다.")
                        : t(`The expression has more than ${MOST_OPERATIONS} operations. The last valid expression is shown.`, `연산이 ${MOST_OPERATIONS}개를 넘는다. 마지막으로 올바르게 입력한 식을 표시한다.`)}</p>
            <GraphView picture={picture} onPick={pick}/>
            <div className="row">
                {NAMES.map((name, i) => used.includes(name) && (
                    <label key={name}>{name} = {values[i].toFixed(2)}{" "}
                        <input type="range" min={-3} max={3} step={0.05} value={values[i]} aria-label={name}
                               onChange={(e) => setValues(values.map((v, k) => (k === i ? Number(e.target.value) : v)))}/>
                    </label>
                ))}
            </div>
            <div className="row">
                <button className={chosen === "reverse" ? "chip on" : "chip"} onClick={() => setMode("reverse")}>reverse mode</button>
                {used.map((name) => <button key={name} className={chosen === name ? "chip on" : "chip"} onClick={() => setMode(name as Mode)}>forward mode, ∂/∂{name}</button>)}
                <button className="chip" disabled={now === 0} aria-label={t("Previous step", "이전 step")} onClick={() => setStep(now - 1)}>◀</button>
                <button className="chip" disabled={now === last} aria-label={t("Next step", "다음 step")} onClick={() => setStep(now + 1)}>▶</button>
                <label>{t("step", "step")} {now}/{last}{" "}
                    <input type="range" min={0} max={last} value={now} aria-label={t("step of the evaluation", "계산 step")} onChange={(e) => setStep(Number(e.target.value))}/>
                </label>
            </div>
            <div className="formula" aria-live="off">
                <small>{now === 0 ? t("nothing has been evaluated", "아직 계산하지 않음") : now <= n ? t("evaluation", "값의 계산") : chosen === "reverse" ? t("reverse sweep", "reverse sweep") : t("tangent sweep", "tangent의 계산")}</small>
                <M x={formula()}/>
            </div>
            {broken && <p className="notice small">{t(`The operation ${title(order.indexOf(broken))} is undefined or overflows at this input.`, `이 입력에서 연산 ${title(order.indexOf(broken))}이(가) 정의되지 않거나 overflow가 생긴다.`)}</p>}
            {!broken && !finite && <p className="notice small">{t("A derivative overflows at this input.", "이 입력에서 미분에 overflow가 생긴다.")}</p>}
            <table>
                <thead><tr><th></th><th>{t("operation", "연산")}</th><th>{t("value", "값")}</th><th>{chosen === "reverse" ? "adjoint" : "tangent"}</th></tr></thead>
                <tbody>
                    {picture.nodes.map((node, i) => (
                        <tr key={i}><th>{node.active ? <b>{name(i)}</b> : name(i)}</th><td>{node.kind === "operation" ? title(i) : node.kind === "input" ? "input" : t("constant", "상수")}</td><td>{node.value ?? ""}</td><td>{node.derivative ?? ""}</td></tr>
                    ))}
                </tbody>
            </table>
            <p className="hint">{t(
                "Figure 1. Computational graph of the expression. Below each node are its value (blue) and its adjoint or tangent (red). The number on an edge is the product of the derivative that arrives at the edge and the local partial derivative. In the reverse mode the numbers on the edges that leave a node add up to its adjoint. A gray node is a constant. Selecting a node moves to the step that computes its derivative.",
                "그림 1. 식의 computational graph. 노드 아래의 파란색 수는 값, 빨간색 수는 adjoint 또는 tangent이다. Edge의 수는 edge에 들어온 미분과 국소 편미분의 곱이다. Reverse mode에서는 한 노드에서 나가는 edge의 수를 모두 더한 값이 그 노드의 adjoint이다. 회색 노드는 상수이다. 노드를 선택하면 그 노드의 미분을 계산하는 step으로 이동한다.")}</p>
        </section>
    )
}

export default GraphLab
