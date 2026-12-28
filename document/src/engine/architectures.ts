// Mirrors python/ai/vision/architectures.py. No weights are needed: parameters, multiplications and
// receptive fields follow from the shapes of the layers.

export type Style = "plain" | "bottleneck" | "separable" | "convnext"

export interface Layer {
    inp: number
    out: number
    k: number
    stride: number
    groups: number
    dilation: number
    weights: boolean        // false for pooling
    extra: number           // parameters per output map: 1 for a bias, 2 for batch normalization
    whole: boolean          // reads one value per map, as in squeeze-and-excitation
}

export interface Block {
    name: string
    layers: Layer[]
    residual: boolean       // the input is added to the output
    shortcut: Layer[]       // layers on the path of the input
    scales: number          // further parameters, such as a scale per map
}

export interface Network {
    name: string
    size: number            // height and width of the input
    blocks: Block[]
    classes: number
    hidden: number[]        // fully connected layers before the last one
    final: number           // positions per axis read by the first of them
    norm: number            // normalization in front of the classifier
}

export interface Report {
    name: string
    maps: number
    size: number
    parameters: number
    multiplications: number
    field: number           // width of the receptive field in input pixels
    step: number            // distance between adjacent units in input pixels
    variance: number        // of the influence of the input pixels on one unit, along one axis
}

const layer = (inp: number, out: number, k: number, more: Partial<Layer> = {}): Layer =>
    ({inp, out, k, stride: 1, groups: 1, dilation: 1, weights: true, extra: 2, whole: false, ...more})
const block = (name: string, layers: Layer[], more: Partial<Block> = {}): Block => ({name, layers, residual: false, shortcut: [], scales: 0, ...more})
const network = (name: string, size: number, blocks: Block[], more: Partial<Network> = {}): Network =>
    ({name, size, blocks, classes: 1000, hidden: [], final: 1, norm: 0, ...more})

const parameters = (l: Layer): number => (l.weights ? l.out * (l.inp / l.groups * l.k ** 2 + l.extra) : 0)
const sizeAfter = (l: Layer, n: number): number => (l.whole ? n : Math.ceil(n / l.stride))
const multiplications = (l: Layer, n: number): number => (l.weights ? l.out * (l.inp / l.groups) * l.k ** 2 * (l.whole ? 1 : n * n) : 0)
const sum = (values: number[]): number => values.reduce((a, b) => a + b, 0)

// One row per block, then one for the classifier.
export const report = (net: Network): Report[] => {
    let [n, maps, field, step, variance] = [net.size, 3, 1, 1, 0]
    const out = net.blocks.map((b): Report => {
        const before = n
        let [products, added] = [0, 0]
        for (const l of b.layers) {
            n = sizeAfter(l, n)
            products += multiplications(l, n)
            if (l.whole) continue
            field += l.dilation * (l.k - 1) * step
            // A uniform kernel of k taps has the variance (k^2 - 1) / 12.
            added += (l.dilation * step) ** 2 * (l.k ** 2 - 1) / 12
            step *= l.stride
            maps = l.out
        }
        // Half of the influence passes along the shortcut, which adds no spread.
        variance += b.residual ? added / 2 : added
        return {
            name: b.name, maps, size: n, field, step, variance,
            parameters: b.scales + sum([...b.layers, ...b.shortcut].map(parameters)),
            multiplications: products + sum(b.shortcut.map((l) => multiplications(l, sizeAfter(l, before)))),
        }
    })
    let inp = maps * net.final ** 2
    let [weights, products] = [net.norm, 0]
    for (const units of [...net.hidden, net.classes]) {
        weights += (inp + 1) * units
        products += inp * units
        inp = units
    }
    return [...out, {name: "classifier", maps: net.classes, size: 1, parameters: weights, multiplications: products, field: net.size, step: 0, variance}]
}

export interface Influence {
    size: number
    data: Float64Array
}

// Distribute the influence on the outputs of a layer over its inputs, along both axes.
const spread = (g: Influence, l: Layer, size: number): Influence => {
    if (l.whole || (l.k === 1 && l.stride === 1)) return g
    const n = g.size
    // The padding that "same" adds, with the smaller part first.
    const before = Math.floor(Math.max((n - 1) * l.stride + l.dilation * (l.k - 1) + 1 - size, 0) / 2)
    const once = (from: Float64Array, cols: number): Float64Array => {
        // Rows become columns, so two calls spread along both axes and restore the order.
        const to = new Float64Array(cols * size)
        for (let u = 0; u < l.k; u++) for (let r = 0; r < n; r++) {
            const at = l.stride * r + l.dilation * u - before
            if (at < 0 || at >= size) continue
            for (let c = 0; c < cols; c++) to[c * size + at] += from[r * cols + c] / l.k
        }
        return to
    }
    return {size, data: once(once(g.data, n), size)}
}

// Derivative of the central unit after block `upto` by every input pixel, for uniform kernels with
// sum 1 and no activation function. Residual blocks average their two paths.
export const influence = (net: Network, upto: number): Influence => {
    const sizes = [net.size]
    for (const l of net.blocks.slice(0, upto + 1).flatMap((b) => b.layers)) sizes.push(sizeAfter(l, sizes[sizes.length - 1]))
    const n = sizes[sizes.length - 1]
    let g: Influence = {size: n, data: new Float64Array(n * n)}
    g.data[Math.floor(n / 2) * (n + 1)] = 1
    for (const b of net.blocks.slice(0, upto + 1).reverse()) {
        let straight = g
        for (const l of [...b.layers].reverse()) {
            sizes.pop()
            g = spread(g, l, sizes[sizes.length - 1])
        }
        if (!b.residual) continue
        for (const l of b.shortcut) straight = spread(straight, l, g.size)
        g = {size: g.size, data: g.data.map((v, i) => (v + straight.data[i]) / 2)}
    }
    return g
}

const vgg16 = (): Network => {
    let inp = 3
    const blocks = ([[2, 64], [2, 128], [3, 256], [3, 512], [3, 512]] as const).flatMap(([count, out], stage) => [
        ...Array.from({length: count}, (_, i) => {
            const b = block(`conv${stage + 1}.${i + 1}`, [layer(inp, out, 3, {extra: 1})])
            inp = out
            return b
        }),
        block(`pool${stage + 1}`, [layer(out, out, 2, {stride: 2, weights: false})]),
    ])
    return network("VGG-16", 224, blocks, {hidden: [4096, 4096], final: 7})
}

const resnet = (name: string, depths: number[], bottleneck: boolean): Network => {
    let inp = 64
    const blocks = depths.flatMap((count, stage) => Array.from({length: count}, (_, i) => {
        const width = 64 * 2 ** stage
        const out = bottleneck ? 4 * width : width
        const stride = stage && !i ? 2 : 1
        const layers = bottleneck ? [layer(inp, width, 1, {stride}), layer(width, width, 3), layer(width, out, 1)] : [layer(inp, out, 3, {stride}), layer(out, out, 3)]
        const shortcut = inp === out && stride === 1 ? [] : [layer(inp, out, 1, {stride})]
        inp = out
        return block(`conv${stage + 2}.${i + 1}`, layers, {residual: true, shortcut})
    }))
    return network(name, 224, [block("conv1", [layer(3, 64, 7, {stride: 2})]), block("pool1", [layer(64, 64, 3, {stride: 2, weights: false})]), ...blocks])
}

const separable = (inp: number, out: number, k = 3, stride = 1, dilation = 1): Layer[] => [layer(inp, inp, k, {stride, groups: inp, dilation}), layer(inp, out, 1)]

const mobilenet = (): Network => {
    let inp = 32
    const plan: Array<[number, number]> = [[64, 1], [128, 2], [128, 1], [256, 2], [256, 1], [512, 2], ...Array<[number, number]>(5).fill([512, 1]), [1024, 2], [1024, 1]]
    return network("MobileNet", 224, [block("conv1", [layer(3, 32, 3, {stride: 2})]), ...plan.map(([out, stride], i) => {
        const b = block(`conv${i + 2}`, separable(inp, out, 3, stride))
        inp = out
        return b
    })])
}

// Depthwise layer with one normalization, then 1x1 layers with four times as many maps.
const inverted = (maps: number, k: number, dilation = 1): Layer[] =>
    [layer(maps, maps, k, {groups: maps, dilation, extra: 3}), layer(maps, 4 * maps, 1, {extra: 1}), layer(4 * maps, maps, 1, {extra: 1})]

const convnextTiny = (): Network => {
    let inp = 96
    const blocks = ([[3, 96], [3, 192], [9, 384], [3, 768]] as const).flatMap(([count, out], stage) => {
        const down = stage ? [block(`down${stage + 1}`, [layer(inp, out, 2, {stride: 2, extra: 1})], {scales: 2 * inp})] : []
        inp = out
        // The output of every block is multiplied by a learned scale per map.
        return [...down, ...Array.from({length: count}, (_, i) => block(`conv${stage + 1}.${i + 1}`, inverted(out, 7), {residual: true, scales: out}))]
    })
    return network("ConvNeXt-T", 224, [block("stem", [layer(3, 96, 4, {stride: 4, extra: 3})]), ...blocks], {norm: 2 * 768})
}

// EfficientNet-B0. Python also scales it, which only the table of the page needs.
const efficientnet = (): Network => {
    let inp = 32
    const plan = [[1, 16, 1, 3, 1], [6, 24, 2, 3, 2], [6, 40, 2, 5, 2], [6, 80, 3, 3, 2], [6, 112, 3, 5, 1], [6, 192, 4, 5, 2], [6, 320, 1, 3, 1]]
    const blocks = plan.flatMap(([expand, out, count, k, s], stage) => Array.from({length: count}, (_, i) => {
        const [stride, inner, few] = [i ? 1 : s, expand * inp, inp / 4]
        const residual = inp === out && stride === 1
        const layers = [...(expand > 1 ? [layer(inp, inner, 1)] : []), layer(inner, inner, k, {stride, groups: inner}),
            layer(inner, few, 1, {extra: 1, whole: true}), layer(few, inner, 1, {extra: 1, whole: true}), layer(inner, out, 1)]
        inp = out
        return block(`conv${stage + 2}.${i + 1}`, layers, {residual})
    }))
    return network("EfficientNet-B0", 224, [block("conv1", [layer(3, 32, 3, {stride: 2})]), ...blocks, block("conv9", [layer(inp, 1280, 1)])])
}

export const NETWORKS: Network[] = [vgg16(), resnet("ResNet-34", [3, 4, 6, 3], false), resnet("ResNet-50", [3, 4, 6, 3], true), mobilenet(), efficientnet(), convnextTiny()]

export interface StackSetting {
    style: Style
    depth: number
    k: number
    dilation: number
    residual: boolean
}

// Three stages of `depth` blocks. The first block of the later stages halves the size.
export const stack = ({style, depth, k, dilation, residual}: StackSetting, width = 64, size = 96): Network => {
    const layers = (out: number): Layer[] => {
        const middle = {dilation}
        if (style === "plain") return [layer(out, out, k, middle), layer(out, out, k, middle)]
        if (style === "bottleneck") return [layer(out, out / 4, 1), layer(out / 4, out / 4, k, middle), layer(out / 4, out, 1)]
        if (style === "separable") return [...separable(out, out, k, 1, dilation), ...separable(out, out, k, 1, dilation)]
        return inverted(out, k, dilation)
    }
    return network("stack", size, [block("conv1", [layer(3, width, 3)]), ...[0, 1, 2].flatMap((stage) => {
        const out = width * 2 ** stage
        const down = stage ? [block(`down${stage + 1}`, [layer(out / 2, out, 2, {stride: 2})])] : []
        return [...down, ...Array.from({length: depth}, (_, i) => block(`conv${stage + 1}.${i + 1}`, layers(out), {residual}))]
    })], {classes: 10})
}
