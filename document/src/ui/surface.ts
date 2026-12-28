import * as THREE from "three"

type Rgb = [number, number, number]

// 정사각형 위의 함수를 높이로 나타낸 곡면. 꼭짓점은 (cells + 1)²개이고 r * (cells + 1) + c 순서로 센다.
// 첫째 좌표는 +x, 둘째 좌표는 -z 방향으로 커진다.
export class Surface {
    readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshLambertMaterial>
    readonly heights: Float64Array

    constructor(readonly cells: number, readonly size: number) {
        const n = cells + 1
        this.heights = new Float64Array(n * n)
        const index: number[] = []
        for (let r = 0; r < cells; r++) for (let c = 0; c < cells; c++) {
            const i = r * n + c
            index.push(i, i + 1, i + n + 1, i, i + n + 1, i + n)
        }
        const geometry = new THREE.BufferGeometry()
        geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * n * n), 3))
        geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(3 * n * n), 3))
        geometry.setIndex(index)
        this.mesh = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({vertexColors: true, flatShading: true, side: THREE.DoubleSide}))
        // 높이가 계속 바뀌므로 처음 만든 경계 구로 화면 밖인지 판단하지 않는다.
        this.mesh.frustumCulled = false
    }

    // 꼭짓점 i의 좌표. 두 값 모두 -1..1이다.
    coordinate(i: number): [number, number] {
        const n = this.cells + 1
        return [2 * (i % n) / this.cells - 1, 2 * Math.floor(i / n) / this.cells - 1]
    }

    paint(height: (i: number) => number, color: (i: number) => Rgb) {
        const {position, color: tint} = this.mesh.geometry.attributes
        const shade = new THREE.Color()
        for (let i = 0; i < this.heights.length; i++) {
            const [a, b] = this.coordinate(i)
            this.heights[i] = height(i)
            position.setXYZ(i, a * this.size / 2, this.heights[i], -b * this.size / 2)
            const [red, green, blue] = color(i)
            shade.setRGB(red / 255, green / 255, blue / 255, THREE.SRGBColorSpace)
            tint.setXYZ(i, shade.r, shade.g, shade.b)
        }
        position.needsUpdate = tint.needsUpdate = true
        // 누른 위치를 찾는 계산이 이 경계를 쓴다.
        this.mesh.geometry.computeBoundingSphere()
    }

    // 좌표 (a, b)에서 곡면 위의 점. lift만큼 띄운다.
    on(a: number, b: number, lift = 0): THREE.Vector3 {
        const n = this.cells + 1
        const clamp = (v: number) => Math.min(Math.max((v + 1) / 2 * this.cells, 0), this.cells)
        const [x, y] = [clamp(a), clamp(b)]
        const [c, r] = [Math.min(Math.floor(x), this.cells - 1), Math.min(Math.floor(y), this.cells - 1)]
        const [u, v] = [x - c, y - r]
        const h = (i: number, j: number) => this.heights[(r + i) * n + c + j]
        const height = (1 - v) * ((1 - u) * h(0, 0) + u * h(0, 1)) + v * ((1 - u) * h(1, 0) + u * h(1, 1))
        return new THREE.Vector3((2 * x / this.cells - 1) * this.size / 2, height + lift, -(2 * y / this.cells - 1) * this.size / 2)
            .add(this.mesh.position)
    }
}

// 격자 위의 값이 0이 되는 선. 좌표가 -1..1인 점을 두 개씩 묶어 돌려준다.
export const zeroLine = (values: ArrayLike<number>, cells: number): Array<[number, number]> => {
    const n = cells + 1
    const points: Array<[number, number]> = []
    for (let r = 0; r < cells; r++) for (let c = 0; c < cells; c++) {
        const corners: Array<[number, number, number]> = ([[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]] as const).map(([x, y]) => [x, y, values[y * n + x]])
        const cuts = corners.flatMap(([x, y, v], i) => {
            const [x2, y2, w] = corners[(i + 1) % 4]
            if (v > 0 === w > 0) return []
            const t = v / (v - w)
            return [[2 * (x + t * (x2 - x)) / cells - 1, 2 * (y + t * (y2 - y)) / cells - 1] as [number, number]]
        })
        // 네 변을 모두 지나면 두 선분이 있다.
        points.push(...cuts)
    }
    return points
}
