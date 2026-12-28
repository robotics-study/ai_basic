// A seeded generator that yields the same numbers in Python and in the browser:
// the 32-bit generator mulberry32, with normal samples by the Box-Muller transform.
export class Rng {
    private state: number

    constructor(seed: number) {
        this.state = seed >>> 0
    }

    // A number in [0, 1).
    uniform(): number {
        this.state = (this.state + 0x6d2b79f5) >>> 0
        let t = this.state
        t = Math.imul(t ^ (t >>> 15), t | 1)
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
        return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32
    }

    normal(): number {
        // 1 - u lies in (0, 1], so the logarithm is finite.
        const radius = Math.sqrt(-2 * Math.log(1 - this.uniform()))
        return radius * Math.cos(2 * Math.PI * this.uniform())
    }

    normals(n: number): Float64Array {
        return Float64Array.from({length: n}, () => this.normal())
    }

    // Fisher-Yates shuffle of 0, ..., n - 1.
    permutation(n: number): number[] {
        const order = Array.from({length: n}, (_, i) => i)
        for (let i = n - 1; i > 0; i--) {
            const j = Math.floor(this.uniform() * (i + 1));
            [order[i], order[j]] = [order[j], order[i]]
        }
        return order
    }
}
