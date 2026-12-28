import {Maps} from "./cnn"
import {concat, conv3} from "./conv"
import {Tensor, Weights} from "./weights"

// A class-conditional U-Net that predicts the noise in a 28x28 image.
//
//     28x28: in -> down1 ------------------------------> up1 -> out
//     14x14:          `-> down2 -------------> up2 --'
//     7x7:                   `-> down3 -> mid --'
//
// Every block is a residual block of two 3x3 convolutions. The embedding of the time and the class
// scales and shifts its activations. The two long connections concatenate the maps of equal size.

const GROUPS = 8
export const NO_CLASS = 10          // row of the class table that stands for "no condition"

export type Layer = "in" | "down1" | "down2" | "down3" | "mid" | "up2" | "up1" | "out"
export type UnetTrace = Record<Layer, Maps>

const silu = (v: number) => v / (1 + Math.exp(-v))
const each = (x: Maps, f: (v: number, i: number) => number): Maps => ({...x, data: x.data.map(f)})

// 1x1 convolution: a linear map of the values at every pixel.
const conv1 = (x: Maps, w: Tensor, b: Tensor): Maps => {
    const [out, inp] = w.shape
    const area = x.size * x.size
    const data = new Float64Array(out * area)
    for (let o = 0; o < out; o++) {
        data.fill(b.data[o], o * area, (o + 1) * area)
        for (let i = 0; i < inp; i++) for (let c = 0; c < area; c++) data[o * area + c] += w.data[o * inp + i] * x.data[i * area + c]
    }
    return {maps: out, size: x.size, data}
}

// Each group of maps gets mean 0 and variance 1, then each map its own scale and shift.
const groupNorm = (x: Maps, scale: Tensor, shift: Tensor): Maps => {
    const [area, width] = [x.size * x.size, x.data.length / GROUPS]
    const data = new Float64Array(x.data.length)
    for (let g = 0; g < GROUPS; g++) {
        let [mean, square] = [0, 0]
        for (let i = g * width; i < (g + 1) * width; i++) mean += x.data[i] / width
        for (let i = g * width; i < (g + 1) * width; i++) square += (x.data[i] - mean) ** 2 / width
        const std = Math.sqrt(square + 1e-5)
        for (let i = g * width; i < (g + 1) * width; i++) {
            const m = Math.floor(i / area)
            data[i] = (x.data[i] - mean) / std * scale.data[m] + shift.data[m]
        }
    }
    return {...x, data}
}

const affine = (w: Tensor, b: Tensor, x: Float64Array): Float64Array => Float64Array.from(b.data, (sum, r) => {
    for (let c = 0; c < x.length; c++) sum += w.data[r * x.length + c] * x[c]
    return sum
})

// Sines and cosines of 1000 t at geometrically spaced frequencies between 1 and 1/10000.
const timeFeatures = (t: number, size: number): Float64Array => {
    const half = size / 2
    return Float64Array.from({length: size}, (_, i) => {
        const angle = 1000 * t * 10000 ** (-(i % half) / (half - 1))
        return i < half ? Math.sin(angle) : Math.cos(angle)
    })
}

const halve = (x: Maps): Maps => {
    const n = x.size / 2
    const data = new Float64Array(x.maps * n * n)
    for (let m = 0, i = 0; m < x.maps; m++) for (let r = 0; r < x.size; r++) for (let c = 0; c < x.size; c++, i++) {
        data[(m * n + (r >> 1)) * n + (c >> 1)] += x.data[i] / 4
    }
    return {maps: x.maps, size: n, data}
}

const double = (x: Maps): Maps => {
    const n = 2 * x.size
    const data = new Float64Array(x.maps * n * n)
    for (let m = 0, i = 0; m < x.maps; m++) for (let r = 0; r < n; r++) for (let c = 0; c < n; c++, i++) {
        data[i] = x.data[(m * x.size + (r >> 1)) * x.size + (c >> 1)]
    }
    return {maps: x.maps, size: n, data}
}

// The generator pauses after every convolution. A page can then spread one evaluation over several
// frames and stay responsive.
function* block(w: Record<string, Tensor>, name: string, x: Maps, emb: Float64Array): Generator<void, Maps> {
    const p = (key: string) => w[`${name}.${key}`]
    let h = conv3(each(groupNorm(x, p("n1.g"), p("n1.b")), silu), p("c1.w"), p("c1.b"))
    yield
    const film = affine(p("e.w"), p("e.b"), emb)
    const area = h.size * h.size
    const maps = h.maps
    h = each(groupNorm(h, p("n2.g"), p("n2.b")), (v, i) => {
        const m = Math.floor(i / area)
        return silu(v * (1 + film[m]) + film[maps + m])
    })
    h = conv3(h, p("c2.w"), p("c2.b"))
    yield
    // A 1x1 convolution adapts the number of maps of the residual connection.
    const skip = p("s.w") ? conv1(x, p("s.w"), p("s.b")) : x
    return each(h, (v, i) => v + skip.data[i])
}

// Activations of every block and the predicted noise "out", for one image.
export function* evaluate({tensors: w}: Weights, x: Float64Array, t: number, label: number): Generator<void, UnetTrace> {
    const width = w["class.w"].shape[1]
    const emb = affine(w["time.w"], w["time.b"], timeFeatures(t, w["time.w"].shape[1]))
        .map((v, i) => silu(v + w["class.w"].data[label * width + i]))
    const first = conv3({maps: 1, size: 28, data: x}, w["in.w"], w["in.b"])
    const down1 = yield* block(w, "down1", first, emb)
    const down2 = yield* block(w, "down2", halve(down1), emb)
    const down3 = yield* block(w, "down3", halve(down2), emb)
    const mid = yield* block(w, "mid", down3, emb)
    const up2 = yield* block(w, "up2", concat(double(mid), down2), emb)
    const up1 = yield* block(w, "up1", concat(double(up2), down1), emb)
    const out = conv3(each(groupNorm(up1, w["out.n.g"], w["out.n.b"]), silu), w["out.w"], w["out.b"])
    return {in: first, down1, down2, down3, mid, up2, up1, out}
}

export const forward = (w: Weights, x: Float64Array, t: number, label: number): UnetTrace => {
    const work = evaluate(w, x, t, label)
    for (;;) {
        const {done, value} = work.next()
        if (done) return value
    }
}
