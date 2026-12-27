import {useEffect} from "react"
import * as THREE from "three"
import {COLORS} from "../engine/scenes"
import {Thing, World} from "../engine/tabletop"
import {useTr} from "../i18n"
import {empty, rod} from "../ui/flow"
import StageBox from "../ui/StageBox"
import {Stage, useScene} from "../ui/useScene"

// 탁자 위의 SCARA 팔. 카메라 이미지의 한 픽셀이 탁자에서 UNIT만큼이다.
const UNIT = 0.25
const TOP = 0.25
const HEIGHT = 0.5                  // 도형의 두께
const ARM = 2.6                     // 팔이 지나는 높이
const LINK = 5.6
const BASE = new THREE.Vector3(0, 0, -5.9)
const SECONDS = 0.28                // 한 step의 움직임에 걸리는 시간

// 위치 p는 픽셀 p - 1과 p 사이의 경계이므로 그 점의 탁자 좌표는 (p - 16) * UNIT이다.
const onTable = (x: number, y: number, lift = 0) => new THREE.Vector3((x - 16) * UNIT, TOP + lift, (y - 16) * UNIT)

const solid = (thing: Thing): THREE.Object3D => {
    const material = new THREE.MeshLambertMaterial({color: new THREE.Color(...COLORS[thing.color])})
    const r = 5.5 * UNIT
    if (thing.shape === "circle") return new THREE.Mesh(new THREE.CylinderGeometry(r, r, HEIGHT, 32), material)
    if (thing.shape === "square") return new THREE.Mesh(new THREE.BoxGeometry(10 * UNIT, HEIGHT, 10 * UNIT), material)
    if (thing.shape === "triangle") {
        const shape = new THREE.Shape([new THREE.Vector2(0, -r), new THREE.Vector2(r, r - UNIT), new THREE.Vector2(-r, r - UNIT)])
        const mesh = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, {depth: HEIGHT, bevelEnabled: false}), material)
        mesh.rotation.x = Math.PI / 2
        mesh.position.y = HEIGHT / 2
        const group = new THREE.Group()
        group.add(mesh)
        return group
    }
    const group = new THREE.Group()
    for (const [w, d] of [[12, 4], [4, 12]]) group.add(new THREE.Mesh(new THREE.BoxGeometry(w * UNIT, HEIGHT, d * UNIT), material))
    return group
}

// 두 링크로 (x, z)에 닿는 각도. 팔꿈치는 항상 같은 쪽으로 굽힌다.
const reach = (target: THREE.Vector3): [number, number] => {
    const dx = target.x - BASE.x
    const dz = target.z - BASE.z
    const d = Math.min(Math.hypot(dx, dz), 2 * LINK - 1e-6)
    const elbow = Math.acos(Math.min(1, (d * d) / (2 * LINK * LINK) - 1))
    const shoulder = Math.atan2(dz, dx) - Math.atan2(LINK * Math.sin(elbow), LINK + LINK * Math.cos(elbow))
    return [shoulder, elbow]
}

const build = (stage: Stage) => {
    const {scene, redraw, animate} = stage
    const table = new THREE.Mesh(new THREE.BoxGeometry(8.6, 0.5, 8.6), new THREE.MeshLambertMaterial({color: "#d6d3cb"}))
    table.position.y = 0
    const lines: THREE.Vector3[] = []
    for (const v of [0, 16, 32]) lines.push(onTable(v, 0, 0.01), onTable(v, 32, 0.01), onTable(0, v, 0.01), onTable(32, v, 0.01))
    scene.add(table, new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(lines), new THREE.LineBasicMaterial({color: "#8b8778"})))
    const metal = new THREE.MeshLambertMaterial({color: "#4b5563"})
    const joint = new THREE.MeshLambertMaterial({color: "#f59e0b"})
    scene.add(rod(BASE.clone().setY(-0.25), BASE.clone().setY(ARM), 0.45, metal))
    const upper = new THREE.Group()
    const fore = new THREE.Group()
    upper.position.copy(BASE).setY(ARM)
    upper.add(rod(new THREE.Vector3(), new THREE.Vector3(LINK, 0, 0), 0.22, metal), new THREE.Mesh(new THREE.SphereGeometry(0.4), joint))
    fore.position.set(LINK, 0, 0)
    fore.add(rod(new THREE.Vector3(), new THREE.Vector3(LINK, 0, 0), 0.18, metal), new THREE.Mesh(new THREE.SphereGeometry(0.33), joint))
    upper.add(fore)
    const wrist = new THREE.Group()
    wrist.position.set(LINK, 0, 0)
    fore.add(wrist)
    wrist.add(rod(new THREE.Vector3(), new THREE.Vector3(0, -(ARM - TOP - HEIGHT - 0.35), 0), 0.12, metal))
    const fingers = [-1, 1].map(() => {
        const f = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.7, 0.5), joint)
        wrist.add(f)
        return f
    })
    scene.add(upper)
    const solids = new THREE.Group()
    scene.add(solids)
    let shown: THREE.Object3D[] = []
    let from = onTable(16, 16)
    let to = from.clone()
    let world: World | null = null
    let started = 0
    let clock = 0
    let ticking = false
    const pose = (at: THREE.Vector3) => {
        if (!world) return
        const [shoulder, elbow] = reach(at)
        upper.rotation.y = -shoulder
        fore.rotation.y = -elbow
        // gripper는 팔의 회전과 상관없이 탁자 축에 맞춘다.
        wrist.rotation.y = shoulder + elbow
        const spread = world.closed ? (world.held === null ? 0.12 : 0.6) : 1.5
        fingers.forEach((f, i) => f.position.set((i ? 1 : -1) * spread, -(ARM - TOP - HEIGHT * 0.5), 0))
        if (world.held !== null) shown[world.held].position.copy(at).setY(TOP + HEIGHT * 1.5 + 0.1)
        redraw()
    }
    animate((now) => {
        clock = now
        ticking = true
        const t = Math.min(1, (now - started) / SECONDS)
        pose(from.clone().lerp(to, t * t * (3 - 2 * t)))
    })
    return {
        show: (next: World, jump: boolean) => {
            if (!world || jump || next.things.length !== world.things.length || next.things.some((t, i) => t.color !== world?.things[i].color || t.shape !== world?.things[i].shape)) {
                empty(solids)
                shown = next.things.map((t) => {
                    const s = solid(t)
                    solids.add(s)
                    return s
                })
            }
            next.things.forEach((t, i) => {
                if (i !== next.held) shown[i].position.copy(onTable(t.x, t.y, HEIGHT / 2))
            })
            from = jump || !world ? onTable(next.x, next.y) : to.clone()
            to = onTable(next.x, next.y)
            world = next
            started = clock
            // 움직임을 줄이도록 설정한 독자에게는 animate가 불리지 않으므로 바로 옮긴다.
            if (!ticking) pose(to)
            redraw()
        },
    }
}

const RobotView = ({world, jump}: {world: World; jump: boolean}) => {
    const t = useTr()
    const {box, handle, error, move} = useScene({from: [0, 13, 12], target: [0, 0, -0.5], fov: 34}, build)
    useEffect(() => void handle?.show(world, jump), [handle, world, jump])
    return <StageBox box={box} error={error} move={move} label={t("Robot arm on the table in 3D", "탁자 위 로봇 팔의 3D 그림")}/>
}

export default RobotView
