import * as THREE from "three"
import {label} from "./tiles"
import {dispose, Stage} from "./useScene"

// layer 그림이 함께 쓰는 부품: 비스듬히 선 판, 신호가 지나는 관, 예측 막대.

export type Point = [number, number, number]

export interface Pipe {
    path: Point[]
    color: string
    stage?: number          // 같은 stage의 신호는 동시에 움직인다. 없으면 흐린 관이고 신호가 지나지 않는다.
}

export interface Prediction {
    char: string
    probability: number
    excluded?: boolean      // sampling에서 제외된 후보. 흐리게 그린다.
}

// 판은 입력 쪽(-x)과 독자 쪽(+z) 사이를 본다. 옆으로 완전히 세우면 칸이 눌려 보인다.
export const TURN = 0.8
const ACROSS = new THREE.Vector3(Math.cos(TURN), 0, Math.sin(TURN))
const FRONT = new THREE.Vector3(-Math.sin(TURN), 0, Math.cos(TURN))

export interface Plane {
    x: number
    y: number
    side: number            // 가로 길이
    height?: number         // 없으면 정사각형
}

// 판 위의 점. right와 down은 0..1이다.
export const onPlane = ({x, y, side, height = side}: Plane, right: number, down: number, lift = 0.03): THREE.Vector3 =>
    new THREE.Vector3(x, y + (0.5 - down) * height, 0).addScaledVector(ACROSS, (right - 0.5) * side).addScaledVector(FRONT, lift)

export const stand = (mesh: THREE.Object3D, {x, y}: Plane) => {
    mesh.position.set(x, y, 0)
    mesh.rotation.y = -TURN
}

export const titleAbove = ({x, y, side, height = side}: Plane, text: string, size = 0.6): THREE.Sprite => {
    const title = label(text, size)
    title.position.set(x, y + height / 2 + 0.6 * size, 0)
    return title
}

// 판에서 네모 칸 하나의 테두리. 선분 네 개의 양 끝점을 돌려준다.
export const frame = (p: Plane, left: number, top: number, right: number, bottom: number): THREE.Vector3[] => {
    const corners = [[left, top], [right, top], [right, bottom], [left, bottom]].map(([a, b]) => onPlane(p, a, b))
    return corners.flatMap((c, i) => [c, corners[(i + 1) % 4]])
}

export const segments = (points: THREE.Vector3[], color: string, opacity = 1): THREE.LineSegments =>
    new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineBasicMaterial({color, transparent: opacity < 1, opacity}))

// 재질을 그대로 두고 선분만 바꾼다. 재질을 화면마다 다시 만들면 shader도 다시 compile된다.
export const redrawSegments = (line: THREE.LineSegments, points: THREE.Vector3[]) => {
    line.geometry.dispose()
    line.geometry = new THREE.BufferGeometry().setFromPoints(points)
}

// 새 물체를 그리기 전에 재질을 모두 버리면 shader가 화면마다 다시 compile된다. 그래서 다음 화면을 그린 뒤에 버린다.
export const empty = (group: THREE.Group) => {
    if (group.children.length === 0) return
    const old = new THREE.Group()
    old.add(...group.children)
    setTimeout(() => dispose(old), 50)
}

const v = ([x, y, z]: Point) => new THREE.Vector3(x, y, z)

export const rod = (a: THREE.Vector3, b: THREE.Vector3, radius: number, material: THREE.Material): THREE.Mesh => {
    const way = b.clone().sub(a)
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, way.length(), 12), material)
    mesh.position.copy(a).add(b).multiplyScalar(0.5)
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), way.normalize())
    return mesh
}

const pipe = ({path, color, stage}: Pipe): THREE.Group => {
    const group = new THREE.Group()
    const faint = stage === undefined
    const material = () => new THREE.MeshLambertMaterial({color, transparent: faint, opacity: faint ? 0.45 : 1})
    const points = path.map(v)
    const end = points[points.length - 1]
    const way = end.clone().sub(points[points.length - 2]).normalize()
    const neck = end.clone().addScaledVector(way, -0.45)
    points.slice(1).forEach((b, i) => {
        group.add(rod(points[i], b === end ? neck : b, faint ? 0.05 : 0.09, material()))
    })
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.24, 0.45, 16), material())
    tip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), way)
    tip.position.copy(end).addScaledVector(way, -0.225)
    return group.add(tip)
}

const along = (path: Point[], t: number): THREE.Vector3 => {
    const points = path.map(v)
    const lengths = points.slice(1).map((p, i) => p.distanceTo(points[i]))
    let left = t * lengths.reduce((a, b) => a + b, 0)
    const i = lengths.findIndex((n) => left <= n || ((left -= n), false))
    return i < 0 ? points[points.length - 1] : points[i].clone().lerp(points[i + 1], left / lengths[i])
}

const SECONDS = 1          // 신호가 한 단계를 지나는 시간

export const addPipes = ({scene, animate}: Stage, pipes: Pipe[]) => {
    pipes.forEach((p) => scene.add(pipe(p)))
    const flows = pipes.flatMap(({path, stage}) => (stage === undefined ? [] : [{path, stage}]))
    const balls = flows.map(() => {
        const ball = new THREE.Mesh(new THREE.SphereGeometry(0.22, 20, 14), new THREE.MeshBasicMaterial({color: "#ff5c8a"}))
        ball.visible = false
        scene.add(ball)
        return ball
    })
    const stages = Math.max(...flows.map((f) => f.stage)) + 1
    animate((now) => {
        const phase = now / SECONDS % (stages + 0.8)
        flows.forEach(({path, stage}, i) => {
            balls[i].visible = phase >= stage && phase < stage + 1
            if (balls[i].visible) balls[i].position.copy(along(path, phase - stage))
        })
    })
}

// 확률 막대를 x에서 오른쪽으로 그린다. 돌려준 함수로 다시 칠한다.
export const addBars = (parent: THREE.Object3D, x: number, top: number, name = "prediction") => {
    const title = label(name, 0.6)
    title.position.set(x + 0.6, top + 0.9, 0)
    const bars = new THREE.Group()
    parent.add(title, bars)
    return (predictions: Prediction[]) => {
        empty(bars)
        predictions.forEach(({char, probability, excluded}, i) => {
            const y = top - i * 0.66
            const width = 0.06 + 2.6 * probability
            const bar = new THREE.Mesh(new THREE.BoxGeometry(width, 0.42, 0.42),
                new THREE.MeshLambertMaterial({color: excluded ? "#94a3b8" : i === 0 ? "#22d3ee" : "#6366f1", transparent: Boolean(excluded), opacity: excluded ? 0.4 : 1}))
            bar.position.set(x + width / 2, y, 0)
            const name = label(char, 0.62)
            // 이름의 오른쪽 끝을 막대 바로 앞에 맞춘다. token은 여러 글자일 수 있다.
            name.position.set(x - 0.15 - name.scale.x / 2, y, 0)
            bars.add(bar, name)
        })
    }
}
