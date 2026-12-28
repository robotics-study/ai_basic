import {useEffect} from "react"
import * as THREE from "three"
import {useTr} from "../i18n"
import {empty, rod} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {label} from "../ui/tiles"
import {Stage, useScene} from "../ui/useScene"

// 계산 그래프. 값은 왼쪽에서 오른쪽으로 흐르고, reverse sweep의 adjoint는 오른쪽에서 왼쪽으로 흐른다.

export interface GraphNode {
    title: string
    value: string | null            // 아직 계산하지 않았으면 null
    derivative: string | null
    kind: "input" | "constant" | "operation"
    depth: number
    active: boolean
    parents: number[]
}

export interface GraphEdge {
    from: number
    to: number
    text: string | null             // 이 edge를 지나는 미분
    active: boolean
}

export interface GraphPicture {
    nodes: GraphNode[]
    edges: GraphEdge[]
    layout: string                  // 노드의 배치가 같으면 같은 문자열
}

const COLORS = {input: "#0ea5c6", constant: "#94a3b8", operation: "#6366f1"}
const WIDTH = 21

// 부모의 평균 높이 순서로 세우면 edge의 교차가 줄어든다.
const arrange = (nodes: GraphNode[], odd: number, even: number): THREE.Vector3[] => {
    const last = Math.max(...nodes.map((n) => n.depth), 1)
    const at = nodes.map(() => new THREE.Vector3())
    for (let depth = 0; depth <= last; depth++) {
        const column = nodes.map((n, i) => ({n, i})).filter(({n}) => n.depth === depth)
        const height = ({n}: {n: GraphNode}) => (n.parents.length ? n.parents.reduce((sum, p) => sum + at[p].y, 0) / n.parents.length : 0)
        if (depth > 0) column.sort((a, b) => height(b) - height(a))
        const pitch = Math.min(depth === 0 ? 5.2 : 3.4, 10.5 / Math.max(column.length, 1))
        const middle = depth === 0 || column.length === 0 ? 0 : 0.6 * column.reduce((sum, x) => sum + height(x), 0) / column.length
        column.forEach(({i}, k) => {
            const y = middle + ((column.length - 1) / 2 - k) * pitch + (depth === 0 || depth === last ? 0 : depth % 2 ? odd : even)
            // 층마다 앞뒤로 조금 어긋나게 두어 여러 층을 건너는 edge가 노드를 지나지 않게 한다.
            at[i].set((depth / last - 0.5) * WIDTH, y, depth === 0 ? 0 : 1.4 * Math.sin(1.9 * depth + k))
        })
    }
    return at
}

// 노드의 이름과 수가 차지하는 높이 안으로 edge가 얼마나 깊이 들어오는지 더한다.
const overlap = (nodes: GraphNode[], at: THREE.Vector3[]): number => {
    let sum = 0
    nodes.forEach((n, to) => n.parents.forEach((from) => {
        const [a, b] = [at[from], at[to]]
        at.forEach((c, i) => {
            if (i === from || i === to || c.x <= a.x || c.x >= b.x) return
            const y = a.y + (b.y - a.y) * (c.x - a.x) / (b.x - a.x) - c.y
            sum += Math.max(0, Math.min(1.7 - y, y + 2))
        })
    }))
    return sum + 0.02 * at.reduce((most, p) => Math.max(most, Math.abs(p.y)), 0) + 10 * at.filter((p) => Math.abs(p.y) > 5.6).length
}

const SHIFTS = [-3, -2, -1, 0, 1, 2, 3]

// 이웃한 층의 높이를 엇갈리게 하는 방법 가운데 edge와 글자가 가장 적게 겹치는 것을 쓴다.
const place = (nodes: GraphNode[]): THREE.Vector3[] => {
    const all = SHIFTS.flatMap((odd) => SHIFTS.map((even) => arrange(nodes, odd, even)))
    const cost = all.map((at) => overlap(nodes, at))
    return all[cost.indexOf(Math.min(...cost))]
}

const ALONG = [0.5, 0.4, 0.6, 0.3, 0.7, 0.22, 0.78]

// edge 위의 수를 적을 자리. 노드의 이름과 수, 이미 적은 수에서 가장 먼 곳을 고른다.
const seat = (a: THREE.Vector3, b: THREE.Vector3, up: number, nodes: THREE.Vector3[], used: THREE.Vector3[]): THREE.Vector3 => {
    // 선이 가파르면 글자의 너비만큼 더 띄워야 선에 걸리지 않는다.
    const lift = up + Math.sign(up) * Math.min(0.8, 0.85 * Math.abs((b.y - a.y) / (b.x - a.x)))
    const spots = ALONG.map((s) => a.clone().lerp(b, s).add(new THREE.Vector3(0, lift, 0.3)))
    const gap = (q: THREE.Vector3, p: THREE.Vector3, below: number, above: number) =>
        Math.max(Math.abs(q.x - p.x) / 2.3, Math.max(q.y - p.y - above, p.y - below - q.y) / 0.6)
    const room = spots.map((q) => Math.min(1, ...nodes.map((p) => gap(q, p, 1.6, 1.2)), ...used.map((p) => gap(q, p, 0, 0))))
    return spots[room.indexOf(Math.max(...room))]
}

const build = ({scene, redraw, onPick}: Stage) => {
    const group = new THREE.Group()
    scene.add(group)
    let balls: THREE.Mesh[] = []
    return {
        paint: ({nodes, edges}: GraphPicture) => {
            empty(group)
            const at = place(nodes)
            const size = nodes.length > 12 ? 0.62 : 0.74
            balls = nodes.map((n, i) => {
                const done = n.value !== null
                const ball = new THREE.Mesh(new THREE.SphereGeometry(n.active ? 0.5 : 0.4, 24, 16),
                    new THREE.MeshLambertMaterial({color: n.active ? "#f59e0b" : COLORS[n.kind], transparent: !done, opacity: done ? 1 : 0.35}))
                ball.position.copy(at[i])
                const lines: Array<[string, string, number]> = [[n.title, "#8b9bb4", 1.05]]
                if (n.value !== null) lines.push([n.value, "#0ea5c6", -0.8])
                if (n.derivative !== null) lines.push([n.derivative, "#f43f5e", -1.4])
                for (const [text, color, y] of lines) {
                    const sprite = label(text, size, color)
                    // 첫 층은 왼쪽이 비어 있으므로 이름을 왼쪽에 두어 위아래 노드의 수와 떨어뜨린다.
                    sprite.position.copy(at[i]).add(y > 0 && n.depth === 0 ? new THREE.Vector3(-1.2, 0, 0) : new THREE.Vector3(0, y, 0))
                    group.add(sprite)
                }
                group.add(ball)
                return ball
            })
            const used: THREE.Vector3[] = []
            edges.forEach(({from, to, text, active}, k) => {
                // x * x처럼 같은 두 노드를 잇는 edge가 둘이면 벌려 놓는다.
                const same = edges.flatMap((e, j) => (e.from === from && e.to === to ? [j] : []))
                const twin = same[0] !== k ? 0.45 : 0
                const shift = new THREE.Vector3(0, twin, 0)
                const [a, b] = [at[from].clone().add(shift), at[to].clone().add(shift)]
                group.add(rod(a, b, active ? 0.09 : 0.045, new THREE.MeshLambertMaterial({color: active ? "#f59e0b" : "#94a3b8"})))
                if (text === null) return
                const sprite = label(text, size * 0.85, "#f59e0b")
                // 같은 노드를 잇는 두 edge의 수는 위와 아래에 나누어 적는다.
                sprite.position.copy(seat(a, b, same.length > 1 && !twin ? -0.4 : 0.35, at, used))
                used.push(sprite.position)
                group.add(sprite)
            })
            redraw()
        },
        listen: (use: (node: number) => void) => onPick(() => balls, (hit) => {
            const i = balls.findIndex((ball) => ball === hit.object)
            if (i >= 0) use(i)
        }),
    }
}

const GraphView = ({picture, onPick}: {picture: GraphPicture; onPick: (node: number) => void}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [-3, 3, 24], target: [0, 0, 0]}, build)
    useEffect(() => handle?.listen(onPick), [handle, onPick])
    useEffect(() => void handle?.paint(picture), [handle, picture])
    return <StageBox box={box} error={error} move={move}
                     label={t("Computational graph of the expression in 3D", "식의 computational graph를 나타낸 3D 그림")}/>
}

export default GraphView
