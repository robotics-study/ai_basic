import * as THREE from "three"

type Rgb = [number, number, number]

// 낮은 값은 어두운 남색, 높은 값은 밝은 노랑. 밝은 테마와 어두운 테마에서 같은 색을 쓴다.
const RAMP: Rgb[] = [[19, 27, 52], [49, 64, 143], [16, 134, 160], [84, 200, 140], [250, 230, 90]]
const NEGATIVE: Rgb = [244, 63, 94]
const ZERO: Rgb = [28, 36, 62]
const POSITIVE: Rgb = [34, 211, 238]

const mix = (a: Rgb, b: Rgb, t: number): Rgb => [0, 1, 2].map((i) => a[i] + (b[i] - a[i]) * t) as Rgb

// 0..1
export const heat = (v: number): Rgb => {
    const x = Math.min(Math.max(v, 0), 1) * (RAMP.length - 1)
    const i = Math.min(Math.floor(x), RAMP.length - 2)
    return mix(RAMP[i], RAMP[i + 1], x - i)
}

// -1..1
export const signed = (v: number): Rgb => mix(ZERO, v < 0 ? NEGATIVE : POSITIVE, Math.min(Math.abs(v), 1))

export const css = (c: Rgb) => `rgb(${c.map(Math.round).join(" ")})`

// 숫자 배열을 픽셀 하나에 값 하나씩 칠한 판.
export class Tile {
    readonly mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>
    private readonly pixels: Uint8Array
    private readonly texture: THREE.DataTexture

    constructor(readonly cols: number, readonly rows: number, width: number, height = width) {
        this.pixels = new Uint8Array(cols * rows * 4).fill(255)
        this.texture = new THREE.DataTexture(this.pixels, cols, rows)
        this.texture.colorSpace = THREE.SRGBColorSpace
        this.texture.magFilter = THREE.NearestFilter
        this.mesh = new THREE.Mesh(
            new THREE.PlaneGeometry(width, height),
            new THREE.MeshBasicMaterial({map: this.texture, side: THREE.DoubleSide}))
    }

    paint(values: ArrayLike<number>, color: (v: number) => Rgb, from = 0) {
        for (let r = 0; r < this.rows; r++) for (let c = 0; c < this.cols; c++) {
            // 텍스처의 첫 줄은 아래쪽이다.
            this.pixels.set(color(values[from + r * this.cols + c]), ((this.rows - 1 - r) * this.cols + c) * 4)
        }
        this.texture.needsUpdate = true
    }

    // 텍스처 좌표를 칸 번호로 바꾼다.
    cell(uv: THREE.Vector2): {row: number; col: number} {
        return {
            row: Math.min(this.rows - 1, Math.floor((1 - uv.y) * this.rows)),
            col: Math.min(this.cols - 1, Math.floor(uv.x * this.cols)),
        }
    }
}

export const label = (text: string, height = 0.42, color = "#8b9bb4"): THREE.Sprite => {
    const canvas = document.createElement("canvas")
    const ctx = canvas.getContext("2d")
    const font = "600 44px ui-monospace, Menlo, monospace"
    if (ctx) {
        ctx.font = font
        canvas.width = Math.ceil(ctx.measureText(text).width) + 12
        canvas.height = 60
        ctx.font = font
        ctx.fillStyle = color
        ctx.textBaseline = "middle"
        ctx.fillText(text, 6, 31)
    }
    const map = new THREE.CanvasTexture(canvas)
    map.colorSpace = THREE.SRGBColorSpace
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map, depthWrite: false}))
    sprite.scale.set(height * canvas.width / canvas.height, height, 1)
    return sprite
}

// 눈에 보이지 않는 글자를 기호로 바꾼다.
export const visible = (c: string) => (c === " " ? "␣" : c === "\n" ? "↵" : c)
