// python/ai/core.py가 쓴 weight 파일을 읽는다. JSON 머리말 뒤에 float32나 행마다 scale이 붙은 int8 값이 이어진다.
export interface Tensor {
    shape: number[]
    data: Float32Array
}

export interface Weights {
    tensors: Record<string, Tensor>
    about: Record<string, unknown>
}

export const parseWeights = (buffer: ArrayBuffer): Weights => {
    const size = new DataView(buffer).getUint32(0, true)
    const {tensors: shapes, int8 = [], ...about} = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size))) as
        {tensors: Record<string, number[]>; int8?: string[]} & Record<string, unknown>
    const tensors: Record<string, Tensor> = {}
    let at = 4 + size
    for (const [name, shape] of Object.entries(shapes)) {
        const n = shape.reduce((a, b) => a * b, 1)
        if (int8.includes(name)) {
            const scale = new Float32Array(buffer, at, shape[0])
            const q = new Int8Array(buffer, at + 4 * shape[0], n)
            const width = n / shape[0]
            tensors[name] = {shape, data: Float32Array.from(q, (v, i) => v * scale[Math.floor(i / width)])}
            at += 4 * shape[0] + n + (-n & 3)
        } else {
            tensors[name] = {shape, data: new Float32Array(buffer, at, n)}
            at += 4 * n
        }
    }
    return {tensors, about}
}

export const softmax = (scores: ArrayLike<number>): Float64Array => {
    const out = Float64Array.from(scores)
    const top = out.reduce((a, b) => Math.max(a, b), -Infinity)
    let total = 0
    for (let i = 0; i < out.length; i++) total += out[i] = Math.exp(out[i] - top)
    return out.map((v) => v / total)
}
