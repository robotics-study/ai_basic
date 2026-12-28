import {matrix, Matrix} from "./mlp"
import {Rng} from "./rng"

// Seeded sets of labeled points in the plane, the same in Python and in the browser.

export type Kind = "overlapping" | "separable" | "xor" | "rings"

export interface Points {
    x: Matrix       // one point per row
    y: Matrix       // labels 0 or 1, one column
}

// The two classes alternate.
export const sample = (kind: Kind, n: number, seed: number): Points => {
    const rng = new Rng(seed)
    const x = matrix(n, 2)
    for (let i = 0; i < n; i++) {
        const [a, b] = [rng.normal(), rng.normal()]
        const label = i % 2
        const side = 2 * label - 1
        let point: [number, number]
        if (kind === "xor") {
            // The clusters (1, 1) and (-1, -1) have label 0, the other two label 1.
            const sign = i % 4 < 2 ? 1 : -1
            point = [sign + 0.3 * a, -side * sign + 0.3 * b]
        } else if (kind === "rings") {
            const [radius, angle] = [1.7 + 0.2 * a, 2 * Math.PI * rng.uniform()]
            point = label ? [radius * Math.cos(angle), radius * Math.sin(angle)] : [0.4 * a, 0.4 * b]
        } else {
            const noise = kind === "overlapping" ? 1 : 0.35
            point = [side + noise * a, 0.6 * side + noise * b]
        }
        x.data.set(point, 2 * i)
    }
    return {x, y: matrix(n, 1, Array.from({length: n}, (_, i) => i % 2))}
}
