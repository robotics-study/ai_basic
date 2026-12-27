import {useMemo, useRef} from "react"

// 같은 글을 이어 쓸 때는 이미 계산한 앞부분을 다시 쓴다.
export const usePrefix = <S,>(tokens: number[], run: (tokens: number[], known: S[]) => S[]): S[] => {
    const kept = useRef<{tokens: number[]; steps: S[]}>({tokens: [], steps: []})
    return useMemo(() => {
        const same = kept.current.tokens.findIndex((v, i) => v !== tokens[i])
        const known = kept.current.steps.slice(0, same < 0 ? undefined : same)
        const steps = run(tokens, known)
        kept.current = {tokens, steps}
        return steps
        // run은 weight가 정해지면 바뀌지 않는다.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [tokens])
}
