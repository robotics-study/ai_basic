import {softmax, Tensor, Weights} from "./weights"

// A stack of feature maps: value (map, row, col) sits at map * size * size + row * size + col.
export interface Maps {
    maps: number
    size: number
    data: Float64Array
}

export const at = (m: Maps, map: number, row: number, col: number): number =>
    row < 0 || col < 0 || row >= m.size || col >= m.size ? 0 : m.data[(map * m.size + row) * m.size + col]

// 3x3 convolution with zero padding, so the maps keep their size.
export const conv = (x: Maps, w: Tensor, b: Tensor): Maps => {
    const [out, inp, k] = w.shape
    const n = x.size
    const pad = k >> 1
    const data = new Float64Array(out * n * n)
    for (let o = 0; o < out; o++) for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
        let sum = b.data[o]
        for (let i = 0; i < inp; i++) for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) {
            sum += w.data[((o * inp + i) * k + u) * k + v] * at(x, i, r + u - pad, c + v - pad)
        }
        data[(o * n + r) * n + c] = sum
    }
    return {maps: out, size: n, data}
}

export const relu = (x: Maps): Maps => ({...x, data: x.data.map((v) => Math.max(v, 0))})

export const pool = (x: Maps): Maps => {
    const n = x.size / 2
    const data = new Float64Array(x.maps * n * n)
    for (let m = 0; m < x.maps; m++) for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
        data[(m * n + r) * n + c] = Math.max(
            at(x, m, 2 * r, 2 * c), at(x, m, 2 * r, 2 * c + 1), at(x, m, 2 * r + 1, 2 * c), at(x, m, 2 * r + 1, 2 * c + 1))
    }
    return {maps: x.maps, size: n, data}
}

export interface CnnTrace {
    input: Maps
    conv1: Maps
    relu1: Maps
    pool1: Maps
    conv2: Maps
    relu2: Maps
    pool2: Maps
    scores: Float64Array
    probs: Float64Array
}

// Every intermediate activation is kept, because the 3D view draws them all.
export const forward = ({tensors: w}: Weights, image: ArrayLike<number>): CnnTrace => {
    const input = {maps: 1, size: 28, data: Float64Array.from(image)}
    const conv1 = conv(input, w["conv1.w"], w["conv1.b"])
    const relu1 = relu(conv1)
    const pool1 = pool(relu1)
    const conv2 = conv(pool1, w["conv2.w"], w["conv2.b"])
    const relu2 = relu(conv2)
    const pool2 = pool(relu2)
    const scores = Float64Array.from(w["fc.b"].data)
    pool2.data.forEach((v, i) => {
        for (let k = 0; k < scores.length; k++) scores[k] += v * w["fc.w"].data[i * scores.length + k]
    })
    return {input, conv1, relu1, pool1, conv2, relu2, pool2, scores, probs: softmax(scores)}
}
