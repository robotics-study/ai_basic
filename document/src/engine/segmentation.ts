import {Maps, pool, relu} from "./cnn"
import {concat, conv3, convTranspose2d} from "./conv"
import {SIZE} from "./shapes"
import {softmax, Weights} from "./weights"

// Mirrors python/ai/vision/segmentation.py.

export const STAGES = ["enc1", "enc2", "enc3", "mid", "dec3", "dec2", "dec1", "out"] as const
export type StageName = typeof STAGES[number]
export type SegmentationTrace = Record<StageName, Maps>

export const forward = ({tensors: w}: Weights, image: Float64Array): SegmentationTrace => {
    const layer = (name: string, x: Maps) => relu(conv3(x, w[`${name}.w`], w[`${name}.b`]))
    const twice = (name: string, x: Maps) => layer(`${name}.2`, layer(`${name}.1`, x))
    const up = (name: string, x: Maps, across: Maps) => {
        const larger = convTranspose2d(x, w[`${name}.up.w`], w[`${name}.up.b`], 2)
        // The network without skip connections has no weights for the maps of the encoder.
        return layer(name, w[`${name}.w`].shape[1] > larger.maps ? concat(larger, across) : larger)
    }
    const enc1 = twice("enc1", {maps: image.length / SIZE ** 2, size: SIZE, data: image})
    const enc2 = twice("enc2", pool(enc1))
    const enc3 = twice("enc3", pool(enc2))
    const mid = twice("mid", pool(enc3))
    const dec3 = up("dec3", mid, enc3)
    const dec2 = up("dec2", dec3, enc2)
    const dec1 = up("dec1", dec2, enc1)
    return {enc1, enc2, enc3, mid, dec3, dec2, dec1, out: conv3(dec1, w["out.w"], w["out.b"])}
}

// The image with a fourth map that is 1 within two pixels of the selected point.
export const prompted = (image: Float64Array, row: number, col: number): Float64Array => {
    const out = new Float64Array(4 * SIZE * SIZE)
    out.set(image)
    for (let i = 0; i < SIZE * SIZE; i++) out[3 * SIZE * SIZE + i] = Number((Math.floor(i / SIZE) - row) ** 2 + (i % SIZE - col) ** 2 <= 4)
    return out
}

const pixels = ({size}: Maps) => size * size

export const probabilities = (out: Maps, pixel: number): Float64Array =>
    softmax(Array.from({length: out.maps}, (_, m) => out.data[m * pixels(out) + pixel]))

export const labels = (out: Maps): Int32Array => Int32Array.from({length: pixels(out)}, (_, i) => {
    let best = 0
    for (let m = 1; m < out.maps; m++) if (out.data[m * pixels(out) + i] > out.data[best * pixels(out) + i]) best = m
    return best
})

// Entry (i, j), at i * classes + j: number of pixels of class i that were labeled j.
export const confusion = (truth: ArrayLike<number>, predicted: ArrayLike<number>, classes: number): Int32Array => {
    const counts = new Int32Array(classes * classes)
    for (let i = 0; i < truth.length; i++) counts[classes * truth[i] + predicted[i]]++
    return counts
}

// Not a number for a class that neither the truth nor the prediction contains.
export const classIou = (counts: Int32Array, classes: number): number[] => Array.from({length: classes}, (_, k) => {
    let union = -counts[k * classes + k]
    for (let j = 0; j < classes; j++) union += counts[k * classes + j] + counts[j * classes + k]
    return union ? counts[k * classes + k] / union : NaN
})
