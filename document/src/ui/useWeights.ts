import {useEffect, useState} from "react"
import {parseWeights, Weights} from "../engine/weights"

// 주소는 Vite가 정한다. 배포 경로가 바뀌어도 고칠 것이 없다.
const files = import.meta.glob<string>("../weights/*.bin", {query: "?url", import: "default", eager: true})
const address = (name: string): string => {
    const url = files[`../weights/${name}.bin`]
    if (!url) throw new Error(`no weights named ${name}`)
    return url
}

const cache = new Map<string, Promise<Weights>>()

const fetchWeights = (name: string): Promise<Weights> => {
    const hit = cache.get(name)
    if (hit) return hit
    const pending = fetch(address(name)).then(async (r) => {
        if (!r.ok) throw new Error(`${name}.bin: HTTP ${r.status}`)
        return parseWeights(await r.arrayBuffer())
    })
    // 실패한 요청은 남겨 두지 않는다. 페이지를 다시 열면 다시 받는다.
    pending.catch(() => cache.delete(name))
    cache.set(name, pending)
    return pending
}

export const useWeights = (name: string): {weights: Weights | null; error: string | null} => {
    const [weights, setWeights] = useState<Weights | null>(null)
    const [error, setError] = useState<string | null>(null)
    useEffect(() => {
        let gone = false
        fetchWeights(name).then(
            (w) => gone || setWeights(w),
            (e: unknown) => gone || setError(e instanceof Error ? e.message : String(e)))
        return () => {
            gone = true
        }
    }, [name])
    return {weights, error}
}
