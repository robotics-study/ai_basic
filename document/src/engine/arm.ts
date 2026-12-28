import {Matrix, matrix} from "./mlp"
import {Rng} from "./rng"

// Gravity torque at the shoulder of a two-link arm, the function that the networks learn.

export const GRAVITY = 9.81
export const MASS = [2, 1.5]                // kg, at the center of each link
export const LENGTH = [0.4, 0.3]            // m

// Torque in N m for joint angles in rad; zero angles are horizontal.
export const torque = (q1: number, q2: number): number =>
    GRAVITY * ((0.5 * MASS[0] + MASS[1]) * LENGTH[0] * Math.cos(q1) + 0.5 * MASS[1] * LENGTH[1] * Math.cos(q1 + q2))

export const LARGEST = torque(0, 0)

// Angles in [-pi, pi) become inputs with variance 1.
export const SCALE = Math.sqrt(3) / Math.PI

export interface Examples {
    x: Matrix
    y: Matrix
}

// Uniform joint angles, and torques divided by the largest one.
export const examples = (n: number, rng: Rng, noise = 0): Examples => {
    const q = Array.from({length: 2 * n}, () => rng.uniform() * 2 * Math.PI - Math.PI)
    const y = Array.from({length: n}, (_, i) => torque(q[2 * i], q[2 * i + 1]) / LARGEST)
    return {x: matrix(n, 2, q.map((v) => v * SCALE)), y: matrix(n, 1, y.map((v) => (noise ? v + noise * rng.normal() : v)))}
}
