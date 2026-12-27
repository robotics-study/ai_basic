// 브라우저 엔진이 python과 같은 숫자를 내는지 확인한다. 기준값은 python -m ai.export_golden이 쓴다.
import {readFileSync} from "node:fs"
import {dirname, join} from "node:path"
import {fileURLToPath} from "node:url"
import {build} from "esbuild"

const root = join(dirname(fileURLToPath(import.meta.url)), "..")
const {outputFiles} = await build({
    stdin: {
        contents: ["weights", "cnn", "rnn", "lstm", "transformer", "seq2seq", "bpe", "llm", "scenes", "clip", "vlm", "tabletop", "vla"].map((m) => `export * as ${m} from "./src/engine/${m}.ts"`).join("\n"),
        resolveDir: root, loader: "ts",
    },
    bundle: true, format: "esm", write: false,
})
const engine = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text).toString("base64")}`)
const golden = JSON.parse(readFileSync(join(root, "scripts/golden.json"), "utf8"))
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
process.exit(failed ? 1 : 0)
