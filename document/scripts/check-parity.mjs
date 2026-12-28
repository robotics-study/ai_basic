// 브라우저 엔진이 python과 같은 숫자를 내는지 확인한다. 기준값은 python -m ai.export_golden이 쓴다.
import {readFileSync} from "node:fs"
import {dirname, join} from "node:path"
import {fileURLToPath} from "node:url"
import {build} from "esbuild"

const root = join(dirname(fileURLToPath(import.meta.url)), "..")
const {outputFiles} = await build({
    stdin: {
        contents: ["ngram", "embeddings", "pretraining", "lora", "reasoning", "weights", "cnn", "rnn", "lstm", "transformer", "seq2seq", "bpe", "llm", "scenes", "clip", "vlm", "tabletop", "vla", "mlp", "points", "linear", "approximation", "autodiff", "expression", "rng", "arm", "optimization", "training", "generalization", "planar", "diffusion", "flow", "vae", "unet", "architectures", "shapes", "detection", "segmentation", "vit", "contrastive"].map((m) => `export * as ${m} from "./src/engine/${m}.ts"`).join("\n"),
        resolveDir: root, loader: "ts",
    },
    bundle: true, format: "esm", write: false,
})
const engine = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text).toString("base64")}`)
const golden = JSON.parse(readFileSync(join(root, "scripts/golden.json"), "utf8"))
const foundations = JSON.parse(readFileSync(join(root, "scripts/golden_foundations.json"), "utf8"))
const vision = JSON.parse(readFileSync(join(root, "scripts/golden_vision.json"), "utf8"))
const generative = JSON.parse(readFileSync(join(root, "scripts/golden_generative.json"), "utf8"))
const language = JSON.parse(readFileSync(join(root, "scripts/golden_language.json"), "utf8"))
const representation = JSON.parse(readFileSync(join(root, "scripts/golden_representation.json"), "utf8"))
const digits = JSON.parse(readFileSync(join(root, "src/data/digits.json"), "utf8"))
const weights = (name) => engine.weights.parseWeights(Uint8Array.from(readFileSync(join(root, `src/weights/${name}.bin`))).buffer)

let failed = 0
const compare = (name, want, got) => {
    const gap = want.length === got.length ? Math.max(...want.map((v, i) => Math.abs(v - got[i]) / Math.max(1, Math.abs(v)))) : Infinity
    const ok = gap < 1e-6
    failed += ok ? 0 : 1
    console.log(`${ok ? "ok  " : "FAIL"} ${name} (${want.length} values, largest gap ${gap.toExponential(1)})`)
}

const {digit, ...layers} = golden.cnn
const trace = engine.cnn.forward(weights("digits_cnn"), digits[digit].map((v) => v / 255))
for (const [name, want] of Object.entries(layers)) compare(`cnn ${name}`, want, trace[name].data ?? trace[name])
for (const kind of ["rnn", "lstm"]) {
    const w = weights(`story_${kind}`)
    const steps = engine[kind].run(w, [...golden[kind].text].map((c) => w.about.alphabet.indexOf(c)))
    compare(`${kind} scores`, golden[kind].scores, steps[steps.length - 1].scores)
    compare(`${kind} gradient norms`, golden[kind].gradientNorms, engine[kind].gradientNorms(w, steps, 1))
}
{
    const {text, ...want} = golden.transformer
    const w = weights("story_transformer")
    const last = engine.transformer.run(w, [...text].map((c) => w.about.alphabet.indexOf(c))).at(-1)
    const got = {scores: last.scores, stream: last.blocks.at(-1).out, weights: last.blocks[1].weights[2]}
    for (const name of Object.keys(want)) compare(`transformer ${name}`, want[name], got[name])
}
{
    const {command, ...want} = golden.seq2seq
    const w = weights("commands_attention")
    const words = [...command.split(" "), "."].map((x) => w.about.words.indexOf(x))
    const steps = engine.seq2seq.decode(w, words, w.about.symbols.indexOf("."))
    for (const name of Object.keys(want)) compare(`seq2seq ${name}`, want[name], steps.flatMap((s) => [...s[name]]))
}
{
    const {text, tokens, ...want} = golden.llm
    const w = weights("story_llm")
    const tokenizer = new engine.bpe.Tokenizer(w.about.merges)
    const got = tokenizer.encode(text)
    compare("bpe tokens", tokens, got)
    const last = engine.llm.run(w, got).at(-1)
    compare("llm scores", want.scores, last.scores)
    compare("llm weights", want.weights, last.blocks[2].weights[3])
}
{
    const {scene, captions, question, tokens, ...want} = golden.vlm
    const vision = weights("scenes_clip")
    const decoder = weights("scenes_vlm")
    const image = engine.scenes.render(scene.map(([cell, color, shape]) => ({cell, color, shape})))
    compare("scene pixels", want.image, image)
    compare("clip image embedding", want.embedding, engine.clip.embedImage(vision, engine.clip.see(vision, image)))
    compare("clip similarity", want.similarity, engine.clip.similarity(vision, image, captions))
    const seen = engine.vlm.imageTokens(vision, decoder, image)
    compare("vlm answer", tokens, engine.vlm.answer(decoder, seen, question))
    const {scores} = engine.vlm.forward(decoder, seen, tokens)
    compare("vlm scores", want.scores, scores.at(-1))
}
{
    const {words, ...want} = golden.vla
    const policy = weights("tabletop_vla")
    const things = [[8, 8, "red", "circle"], [24, 8, "blue", "cross"], [24, 24, "yellow", "square"]].map(([x, y, color, shape]) => ({x, y, color, shape}))
    const world = engine.tabletop.step({things, x: 9, y: 9, closed: false, held: null}, 0, 0, true)
    const camera = engine.tabletop.render(world)
    compare("tabletop pixels", want.image, camera)
    const decision = engine.vla.act(policy, camera, words)
    compare("vla action", want.action, [decision.dx, decision.dy, Number(decision.close)])
    const vocabulary = policy.about.vocabulary
    const {scores} = engine.vlm.forward(policy, engine.vlm.imageTokens(policy, policy, camera), [...words, "?"].map((x) => vocabulary.indexOf(x)))
    compare("vla scores", want.scores, scores.at(-1))
}
{
    const {linear, mlp, points} = engine
    const want = foundations.linear
    const line = linear.leastSquares(mlp.matrix(4, 2, [1, 0, 1, 1, 1, 2.5, 1, 4]), Float64Array.of(1, 2, 2, 5))
    compare("linear least squares", want.leastSquares, [...line.w, line.variance])
    const {x} = points.sample("overlapping", 60, 1)
    compare("linear points", want.points, x.data)
    const {loss, grad} = linear.softmaxObjective(mlp.matrix(3, 2, [0.2, -1, 1.5, 0.3, -0.4, 0.8]), x, Array.from({length: 60}, (_, i) => i % 3))
    compare("linear softmax", want.softmax, [loss, ...grad.data])
    for (const [kind, end] of Object.entries(want.paths)) {
        const set = points.sample(kind, 60, 1)
        const last = linear.descend(set.x, set.y, [2, -1], 1 / linear.smoothness(set.x, 0.01), 300, 0.01).at(-1)
        compare(`linear descent ${kind}`, end, [...last.w, last.loss])
    }
}
{
    const {approximation: a, mlp} = engine
    const want = foundations.approximation
    const net = a.interpolate(Math.exp, 7)
    const x = Array.from({length: 33}, (_, i) => i / 32)
    compare("approximation interpolation", want.interpolation, [net.bias, ...net.weights, ...x.map((v) => a.evaluate(net, v))])
    const saw = a.sawtooth(4)
    compare("approximation sawtooth", want.sawtooth, mlp.forward(saw.spec, saw.params, mlp.matrix(33, 1, x)).z.at(-1).data)
    const grid = mlp.matrix(41 * 41, 2, Array.from({length: 41 * 41}, (_, i) => [i % 41 / 8 - 2.5, Math.floor(i / 41) / 8 - 2.5]).flat())
    for (const {sizes, activation, kind, result} of want.fits) {
        const [spec, set] = [mlp.spec(sizes, {activation}), a.problem(kind)]
        // The browser divides a run into short parts, so the check does the same.
        let fit = a.start(spec, set, 1)
        while (fit.step < 1000) fit = a.advance(spec, set, fit, 1, 40)
        compare(`approximation fit ${kind} ${sizes.join("-")} ${activation}`, result, [fit.loss, fit.accuracy, a.patterns(spec, fit.params, grid)])
    }
}
{
    const {autodiff: ad, mlp: {matrix}} = engine
    const want = foundations.autodiff
    const [x1, x2] = [ad.leaf(matrix(1, 2, [1, -0.5])), ad.leaf(matrix(2, 1, [0.5, 2]))]
    const v = ad.add(ad.mul(x1, x2), ad.sigmoid(x2))
    const w = ad.div(ad.sin(v), ad.exp(ad.cos(x1)))
    const f = ad.add(ad.crossEntropy(ad.sub(ad.tanh(w), ad.relu(v)), [0, 1]), ad.total(ad.matmul(ad.transpose(ad.log(ad.mul(v, v))), w)))
    const grad = ad.adjoints(f)
    const chain = ad.chainGradient(Array(10).fill(ad.tanh), matrix(1, 2, [0.4, -1]), 3)
    const got = {
        value: f.value.data, gradX1: grad.get(x1).data, gradX2: grad.get(x2).data, gradV: grad.get(v).data,
        tangent: ad.tangents(f, new Map([[x1, matrix(1, 2, [0.3, -1])], [x2, matrix(2, 1, [1, 0.2])]])).get(f).data,
        chain: [...chain.grad.data, chain.cost.evaluations, chain.cost.stored],
    }
    for (const [name, value] of Object.entries(want)) compare(`autodiff ${name}`, value, got[name])
}
{
    // The parser exists only in the browser, so its trees are compared with JavaScript's own arithmetic.
    const {autodiff: ad, expression: {parse}, mlp: {matrix}} = engine
    const [a, b, c] = [0.7, -1.3, 2.1]
    const inputs = () => ({x1: ad.leaf(matrix(1, 1, [a]), "x1"), x2: ad.leaf(matrix(1, 1, [b]), "x2"), x3: ad.leaf(matrix(1, 1, [c]), "x3")})
    const cases = {
        "x1 - x2 - x3": [a - b - c, -1], "x1 / x3 / x2": [a / c / b, -a / (c * b * b)], "-x1 * x2 + 2 * (x3 - 1)": [-a * b + 2 * (c - 1), -a],
        "x1 * tanh(x1 * x2 + x2)": [a * Math.tanh(a * b + b), a * (a + 1) / Math.cosh(a * b + b) ** 2],
        "log(1 + exp(-x3 * x2))": [Math.log(1 + Math.exp(-c * b)), -c / (1 + Math.exp(c * b))],
    }
    for (const [text, want] of Object.entries(cases)) {
        const x = inputs()
        const f = parse(text, x)
        compare(`expression ${text}`, want, [f.value.data[0], ad.adjoints(f).get(x.x2).data[0]])
    }
}
{
    const rng = new engine.rng.Rng(7)
    compare("rng uniform", foundations.rng.uniform, Array.from({length: 20}, () => rng.uniform()))
    compare("rng normal", foundations.rng.normal, rng.normals(20))
    compare("rng permutation", foundations.rng.order, rng.permutation(30))
}
{
    const {optimization: o, mlp: {matrix}, rng: {Rng}} = engine
    const want = foundations.optimization
    const surfaces = {quadratic: o.quadratic(20), valley: o.VALLEY, saddle: o.SADDLE}
    for (const [name, path] of Object.entries(want.paths)) {
        const [surface, kind] = name.split(" ")
        compare(`optimization ${name}`, path, o.descend(o.optimizer(kind, 0.05, {decay: 0.1}), surfaces[surface], [-1.5, 1], 60, 0.1, 3).flat())
    }
    const m = new Rng(2).normals(24)
    compare("optimization orthogonalize", want.orthogonal.flat(), [...o.orthogonalize(matrix(4, 6, m)).data, ...o.orthogonalize(matrix(8, 3, m)).data])
    compare("optimization radius", want.radius, [[1, 0], [1, 0.9], [9, 0.5], [0.1, 0.2]].map(([eta, beta]) => o.radius(eta, beta, 0.3)))
    compare("optimization schedule", want.schedule, ["constant", "linear", "cosine"].flatMap((k) => Array.from({length: 40}, (_, t) => o.schedule(k, t, 40, 5))))
}
{
    const {mlp, arm, training, optimization: {optimizer}, rng: {Rng}} = engine
    const {examples, ...runs} = foundations.training
    const set = arm.examples(64, new Rng(0), 0.1)
    compare("arm examples", examples, [...set.y.data].flatMap((y, i) => [set.x.data[2 * i], set.x.data[2 * i + 1], y]))
    for (const [name, want] of Object.entries(runs)) {
        const [norm, activation] = name.split(" ")
        const spec = mlp.spec([2, 8, 8, 8, 1], {activation, gain: 1.5, norm, residual: activation === "relu"})
        const kind = {none: "muon", batch: "adam", layer: "momentum"}[norm]
        const run = new training.Run(spec, optimizer(kind, 0.01, {hidden: ["W2", "W3"]}), set, 16, 4)
        const t = mlp.forward(spec, run.params, set.x)
        const {loss, grad} = mlp.squaredLoss(t.z.at(-1), set.y)
        const {delta} = mlp.backward(spec, run.params, t, grad)
        const labels = mlp.matrix(64, 1, set.y.data.map((v) => Number(v > 0)))
        const stored = mlp.forward(spec, run.params, mlp.matrix(5, 2, set.x.data.slice(0, 10)), t).z.at(-1)
        compare(`training ${name}`, want, [
            loss, ...mlp.logisticLoss(t.z.at(-1), labels).grad.data, ...delta[1].data, ...stored.data,
            ...Array.from({length: 30}, () => run.advance()), run.loss()])
    }
}
{
    const {generalization: g, arm, rng: {Rng}} = engine
    const {x, y} = arm.examples(50, new Rng(99))
    for (const p of [8, 60]) {
        const predictions = [0, 1, 2].flatMap((seed) => {
            const q = g.problem(seed, 20, p, 0.1)
            return [g.ridge(q.d.s, 0), g.ridge(q.d.s, 0.01), g.stopped(q.d.s, 500)].map((kept) => g.predict(q.units, g.solve(q.d, q.y, kept), x))
        })
        compare(`generalization predictions ${p}`, foundations.generalization[`predictions ${p}`], predictions.flatMap((v) => [...v]))
        compare(`generalization bias and variance ${p}`, foundations.generalization[`bias and variance ${p}`], g.biasVariance(predictions, y.data))
    }
}
{
    const {vae: v, mlp: {matrix}, rng: {Rng}} = engine
    const {digit, ...want} = generative.vae
    const file = weights("digits_vae_1")
    const model = v.load(file)
    const x = digits[digit].map((p) => Number(p > 127))
    const {mean, logvar} = v.encode(model, x)
    const work = v.tabulate(model)
    let table = work.next()
    while (!table.done) table = work.next()
    const {reconstruction, kl, elbo} = v.bound(model, x)
    const logPx = v.logEvidence(model, table.value, x)
    const got = {
        encoder: [...mean, ...logvar], decoder: v.decode(model, matrix(1, 2, mean)).data, evidence: [reconstruction, kl, logPx, elbo, logPx - elbo],
        aggregate: v.aggregate(file.tensors["test.mean"].data, file.tensors["test.logvar"].data, matrix(10, 2, new Rng(3).normals(20))),
    }
    for (const name of Object.keys(want)) compare(`vae ${name}`, want[name], got[name])
}
{
    const {planar, mlp: {matrix}, rng: {Rng}} = engine
    const x = matrix(10, 2, new Rng(4).normals(20))
    for (const [kind, want] of Object.entries(generative.planar)) {
        compare(`planar ${kind}`, want, [...planar.draw(kind, 10, new Rng(5)).data, ...planar.density(kind, x, 0.6, 0.8), ...planar.noise(kind, x, 0.6, 0.8).data])
    }
}
{
    const {diffusion: d, planar, rng: {Rng}} = engine
    const want = generative.diffusion
    const x = new Rng(6).normals(20)
    const noise = (at, t) => planar.noise("rim", {rows: 10, cols: 2, data: at}, Math.sqrt(d.keep(t)), Math.sqrt(1 - d.keep(t))).data
    for (const eta of [0, 1]) compare(`diffusion sample ${eta}`, want[`sample ${eta}`], d.sample(noise, x, 12, eta, new Rng(7)).flatMap((v) => [...v]))
    const eps = noise(x, 0.4)
    compare("diffusion steps", want.steps, [...d.diffuse(x, eps, 0.4), ...d.euler(x, eps, 0.4, 0.35), ...d.guided(x, eps, 1.5), d.posteriorStd(0.4, 0.35), d.boundWeight(0.4, 0.35)])
}
{
    const {unet, rng: {Rng}} = engine
    const w = weights("digits_unet")
    const x = Float64Array.from(new Rng(8).normals(784))
    for (const label of [3, unet.NO_CLASS]) {
        const trace = unet.forward(w, x, 0.3, label)
        compare(`unet out ${label}`, generative.unet[`out ${label}`], trace.out.data)
        compare(`unet blocks ${label}`, generative.unet[`blocks ${label}`], Object.values(trace).map(({data}) => data.reduce((a, b) => Math.max(a, Math.abs(b)), 0)))
    }
}
{
    const {flow, mlp: {matrix}, rng: {Rng}} = engine
    const w = weights("flow_rectified")
    const x = matrix(5, 2, new Rng(9).normals(10))
    for (const [name, want] of Object.entries(generative.flow)) {
        const [kind, field] = name.split(" ")
        const u = {linear: () => flow.linear(kind), curved: () => flow.curved(kind), rectified: () => flow.learned(flow.paramsOf(w, `${kind}.`))}[field]()
        const path = flow.integrate(u, x, 8)
        compare(`flow ${name}`, want, [...path.flatMap(({data}) => [...data]), flow.straightness(path)])
    }
}
{
    const {architectures: a} = engine
    const stacks = ["plain", "bottleneck", "separable", "convnext"].flatMap((style) => [
        a.stack({style, depth: 1, k: 3, dilation: 1, residual: false}), a.stack({style, depth: 4, k: 5, dilation: 2, residual: true})])
    ;[...a.NETWORKS, ...stacks].forEach((net, i) => {
        const {name, rows, upto, influence} = vision.architectures.networks[i]
        compare(`architectures ${name} ${i}`, rows, a.report(net).flatMap((r) => [r.maps, r.size, r.parameters, r.multiplications, r.field, r.step, r.variance]))
        const {size, data} = a.influence(net, upto)
        compare(`influence ${name} ${i}`, influence, [...data.slice(Math.floor(size / 2) * size, (Math.floor(size / 2) + 1) * size)])
    })
}
{
    const {detection: d, shapes} = engine
    const want = vision.detection
    const w = weights("shapes_detector")
    const shots = Array.from({length: 8}, (_, i) => shapes.photograph(i + 1))
    const truth = shots.map(({scene}) => scene.things.map((t) => ({kind: t.kind, score: 1, box: shapes.box(t)})))
    const found = shots.map(({image}) => d.nms(d.decode(d.forward(w, image), 0.05), 0.6))
    const raw = d.forward(w, shots[0].image)
    const got = {
        scenes: shots.flatMap(({scene}, i) => scene.things.flatMap((t, j) => [t.kind, t.color, t.light, t.x, t.y, t.r, ...truth[i][j].box])),
        pixels: [...shots[0].image].filter((_, i) => Math.floor(i / 64) % 64 % 7 === 0 && i % 64 % 5 === 0),
        probabilities: raw.p.data, distances: raw.d.data,
        boxes: found.flat().flatMap((x) => [x.kind, x.score, ...x.box]),
        matches: found.flatMap((ds, i) => (ds.length >= truth[i].length ? d.match(ds, truth[i]) : [])),
        ap: [0.5, 0.75, 0.9].map((t) => d.meanAp(found, truth, t)),
        focal: [0, 1].flatMap((y) => [0, 0.5, 2].flatMap((gamma) => {
            const values = [-3, -0.5, 0, 2, 40].map((x) => d.focal(x, y, gamma, 0.25))
            return [...values.map((v) => v.loss), ...values.map((v) => v.grad)]
        })),
        cost: want.cost, assignment: d.hungarian(Array.from({length: 5}, (_, i) => want.cost.slice(7 * i, 7 * i + 7))),
    }
    for (const [name, value] of Object.entries(want)) compare(`detection ${name}`, value, got[name])
}
{
    const {segmentation: s, shapes} = engine
    const want = vision.segmentation
    const {scene, image} = shapes.photograph(1)
    const truth = shapes.classes(scene)
    compare("segmentation classes", want.classes, truth)
    for (const name of ["skip", "plain"]) {
        const {out} = s.forward(weights(`shapes_unet_${name}`), image)
        const scores = [...out.data].filter((_, i) => Math.floor(i / 64) % 64 % 5 === 0 && i % 64 % 3 === 0)
        compare(`segmentation ${name}`, want[name], [...scores, ...s.confusion(truth, s.labels(out), 5)])
    }
    const {out} = s.forward(weights("shapes_unet_prompt"), s.prompted(image, scene.things[0].y, scene.things[0].x))
    compare("segmentation prompt", want.prompt, [...out.data].filter((_, i) => Math.floor(i / 64) % 2 === 0 && i % 2 === 0))
}
{
    const {ngram: {encode, NGram, vocabulary, words}} = engine
    const want = language.ngram
    const known = vocabulary(words(want.text), 12)
    compare("ngram vocabulary", [1], [Number(known.join(" ") === want.vocabulary.join(" "))])
    const tokens = encode(words(want.text), known)
    const back = [...tokens].reverse()
    for (const [method, value] of [["add", 0.5], ["interpolation", 0.7], ["kneser-ney", 0.75]]) {
        compare(`ngram ${method}`, want.perplexity[method], [1, 2, 3, 4].map((n) => new NGram(tokens, n, 12).perplexity(back, method, value)))
    }
}
{
    const v = new engine.embeddings.Vectors(weights("word_vectors"))
    const want = language.embeddings
    const dog = v.find("dog")
    const asked = ["boy", "girl", "he"].map((w) => v.find(w))
    compare("embeddings neighbors", want.neighbors, v.nearest(v.rows[dog], 8, [dog]).flat())
    compare("embeddings analogy", want.analogy, v.nearest(v.analogy(...asked), 5).flat())
    compare("embeddings points", want.points, asked.flatMap((i) => [...v.points[i]]))
}
{
    const {pretraining: p, ngram: {encode, words}} = engine
    const want = language.pretraining
    for (const kind of ["masked", "causal", "span"]) {
        const w = weights(`pretrained_${kind}`)
        const size = w.about.vocabulary.length - p.SPECIAL.length
        const text = encode(words("the cat saw a big dog and ran up the tree."), w.about.vocabulary.slice(0, size))
        const q = p.query(text, 5, kind, size)
        compare(`pretraining ${kind}`, want[kind], p.distribution(p.forward(w, q.tokens, kind, q.shared), q.at, size))
        if (kind === "causal") {
            const work = p.scoring(w, text, 5, size, 10)
            let next = work.next()
            while (!next.done) next = work.next()
            compare("pretraining rescored", want.rescored, next.value.flat())
        }
        if (kind === "span") compare("pretraining generated span", want.generated, p.generateSpan(w, text, 5, size, 5))
    }
}
{
    const {lora, bpe, llm} = engine
    const [base, adapters] = [weights("story_llm"), weights("story_lora")]
    const tokens = lora.prompt(new bpe.Tokenizer(base.about.merges), ["dog", "ball", "park"])
    compare("lora tokens", language.lora.tokens, tokens)
    compare("lora scores", language.lora.scores, llm.run(lora.merge(base, adapters, "r4.", 2), tokens).at(-1).scores)
    compare("lora singular values", language.lora.singular, lora.singularValues(adapters.tensors["r4.b0.q.A"], adapters.tensors["r4.b0.q.B"]))
}
{
    const {reasoning: r, rng: {Rng}} = engine
    const want = language.reasoning
    for (const kind of ["direct", "scratchpad"]) {
        const w = weights(`addition_${kind}`)
        const rng = new Rng(3)
        for (const temperature of [0, 1.5]) {
            const {text, probabilities} = want[`${kind} ${temperature}`]
            const got = r.complete(w, r.prompt(48215, 17390), kind, temperature, rng)
            compare(`reasoning text ${kind} ${temperature}`, r.encode(text), r.encode(got.text))
            compare(`reasoning probabilities ${kind} ${temperature}`, probabilities, got.probabilities)
        }
    }
    compare("reasoning carry chains", want.chains, [[99999, 1], [12345, 23412], [50505, 50505], [95, 5]].map(([a, b]) => r.carryChain(a, b)))
    compare("reasoning formulas", want.formulas, [r.bestOf(0.3, 5), r.majority(0.4, 9), r.verified(0.3, 6, 0.9, 0.2), r.verified(0.3, 6, 0, 0)])
}
{
    const {vit: v, rng: {Rng}} = engine
    const want = representation.vit
    const w = weights("digits_vit")
    const image = digits[2].map((x) => x / 255)
    const {patch, heads} = w.about
    const order = new Rng(1).permutation(w.tensors.position.shape[0] - 1)
    const cut = v.patches(image, 28, patch)
    const moved = v.assemble(order.map((i) => cut[i]), 28, patch)
    const got = v.forward(w, image, 28)
    compare("vit scores", want.scores, got.scores)
    compare("vit stream", want.stream, got.stream.at(-1).flatMap((r) => [...r].filter((_, i) => i % 7 === 0)))
    compare("vit attention", want.weights, got.weights[1][heads - 2].filter((_, i) => i % 5 === 0).flatMap((r) => [...r]))
    compare("vit rearranged patches", want.moved, v.forward(w, moved, 28).scores)
    compare("vit rearranged positions", want.both, v.forward(v.permutePositions(w, order), moved, 28).scores)
    compare("vit cost", want.cost, [...v.attentionCost(3136, 96), ...v.attentionCost(3136, 96, 7)])
}
{
    const c = engine.contrastive
    const want = representation.contrastive
    const rows = Array.from({length: 16}, (_, i) => engine.clip.unit(Float64Array.from(want.raw.slice(3 * i, 3 * i + 3))))
    const [u, v] = [rows.slice(0, 8), rows.slice(8)]
    const {loss, grad} = c.infoNce(u, v, 0.3)
    compare("contrastive loss and gradient", want.loss, [loss, ...grad.flatMap((g) => [...g])])
    compare("contrastive terms", want.terms, [c.alignment(u, v), c.uniformity(u), ...c.manyNegatives(u, v, 0.3)])
    compare("contrastive bounds", want.bounds, [0, 4, 10].flatMap((i) => c.gaussianBound(i, [2, 16, 256, 1024], c.gaussianNoise())))
    compare("contrastive flows", want.flows, ["both", "no stop-gradient", "no predictor"].flatMap((mode) =>
        c.predictorFlow(0.8, 0.4, 0.5, 0.08, mode, 400).filter((_, i) => i % 50 === 0).flat()))
    compare("contrastive fixed points", want.fixed, c.fixedPoints(0.5, 0.08))
    const w = weights("digits_ssl")
    compare("contrastive embeddings", want.embed, w.about.methods.flatMap((_, i) => {
        const {h, z} = c.embed(w.tensors, `m${i}.`, digits[4].map((x) => x / 255))
        return [...h, ...z]
    }))
}
process.exit(failed ? 1 : 0)
