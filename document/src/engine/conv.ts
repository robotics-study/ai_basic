import {Maps} from "./cnn"
import {Tensor} from "./weights"

// Mirrors python/ai/vision/conv.py for square maps.

// Convolution with 3x3 kernels and padding 1. The border is added once, and the nine products of a
// position are written out, because this loop takes nearly all the time of a network.
export const conv3 = (x: Maps, w: Tensor, b: Tensor, stride = 1): Maps => {
    const [out, inp] = w.shape
    const n = x.size
    const m = n + 2
    const padded = new Float64Array(inp * m * m)
    for (let i = 0; i < inp; i++) for (let r = 0; r < n; r++) {
        padded.set(x.data.subarray((i * n + r) * n, (i * n + r + 1) * n), (i * m + r + 1) * m + 1)
    }
    const size = Math.floor((n - 1) / stride) + 1
    const data = new Float64Array(out * size * size)
    for (let o = 0; o < out; o++) {
        const start = o * size * size
        data.fill(b.data[o], start, start + size * size)
        for (let i = 0; i < inp; i++) {
            const [w0, w1, w2, w3, w4, w5, w6, w7, w8] = w.data.subarray((o * inp + i) * 9, (o * inp + i + 1) * 9)
            for (let r = 0; r < size; r++) {
                let p = (i * m + stride * r) * m
                for (let to = start + r * size; to < start + (r + 1) * size; to++, p += stride) {
                    data[to] += w0 * padded[p] + w1 * padded[p + 1] + w2 * padded[p + 2]
                        + w3 * padded[p + m] + w4 * padded[p + m + 1] + w5 * padded[p + m + 2]
                        + w6 * padded[p + 2 * m] + w7 * padded[p + 2 * m + 1] + w8 * padded[p + 2 * m + 2]
                }
            }
        }
    }
    return {maps: out, size, data}
}

// Adjoint of a convolution without padding: every input value adds a copy of its kernel.
export const convTranspose2d = (y: Maps, w: Tensor, b: Tensor, stride: number): Maps => {
    const [inp, out, k] = w.shape
    const n = y.size
    const size = stride * (n - 1) + k
    const data = new Float64Array(out * size * size)
    for (let i = 0; i < out; i++) {
        const start = i * size * size
        data.fill(b.data[i], start, start + size * size)
        for (let o = 0; o < inp; o++) for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) {
            const weight = w.data[((o * out + i) * k + u) * k + v]
            for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
                data[start + (stride * r + u) * size + stride * c + v] += weight * y.data[(o * n + r) * n + c]
            }
        }
    }
    return {maps: out, size, data}
}

export const concat = (a: Maps, b: Maps): Maps => {
    const data = new Float64Array(a.data.length + b.data.length)
    data.set(a.data)
    data.set(b.data, a.data.length)
    return {maps: a.maps + b.maps, size: a.size, data}
}
