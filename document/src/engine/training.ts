import {Examples} from "./arm"
import {backward, forward, init, Matrix, matrix, Params, Spec, squaredLoss} from "./mlp"
import {Optimizer, start, State, step} from "./optimization"
import {Rng} from "./rng"

const pick = ({cols, data}: Matrix, rows: number[]): Matrix => {
    const out = matrix(rows.length, cols)
    rows.forEach((r, i) => out.data.set(data.subarray(r * cols, (r + 1) * cols), i * cols))
    return out
}

// Mini-batch training of the multilayer perceptron with any of the update rules.
export class Run {
    params: Params
    private readonly rng: Rng
    private readonly state: State = start()
    private order: number[] = []

    constructor(readonly spec: Spec, readonly opt: Optimizer, readonly set: Examples, readonly batch: number, seed: number) {
        this.rng = new Rng(seed)
        this.params = init(spec, this.rng)
    }

    // One step on the next batch. Returns the loss of the batch before the step.
    advance(scale = 1): number {
        if (this.order.length < this.batch) this.order = this.rng.permutation(this.set.x.rows)
        const rows = this.order.splice(0, this.batch)
        const t = forward(this.spec, this.params, pick(this.set.x, rows))
        const {loss, grad} = squaredLoss(t.z[t.z.length - 1], pick(this.set.y, rows))
        const {grads} = backward(this.spec, this.params, t, grad)
        this.params = step(this.opt, this.params, grads, this.state, scale)
        return loss
    }

    output(x: Matrix): Matrix {
        const {z} = forward(this.spec, this.params, x)
        return z[z.length - 1]
    }

    // Loss over all examples.
    loss(): number {
        return squaredLoss(this.output(this.set.x), this.set.y).loss
    }
}
