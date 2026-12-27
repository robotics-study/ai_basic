// Robot commands and the action sequences they stand for. Mirrors python/ai/attention/commands.py.
const ACTIONS: Record<string, string> = {walk: "F", back: "B", left: "L", right: "R"}
const COUNTS: Record<string, number> = {twice: 2, thrice: 3}

// A command is a list of clauses joined by "then" or "after".
export const isCommand = (words: string[]): boolean => {
    let previous = "join"
    for (const word of words) {
        const kind = word in ACTIONS ? "action" : word in COUNTS ? "count" : word === "then" || word === "after" ? "join" : "unknown"
        const allowed = previous === "join" ? kind === "action" : previous === "action" ? kind !== "action" : kind === "join"
        if (!allowed || kind === "unknown") return false
        previous = kind
    }
    return previous !== "join"
}

// The correct answer, computed by rule. "after" puts its clause in front of everything so far.
export const execute = (words: string[]): string[] => {
    let out: string[] = []
    let clause: string[] = []
    let inFront = false
    for (const word of [...words, "then"]) {
        if (word in ACTIONS) clause = [ACTIONS[word]]
        else if (word in COUNTS) clause = Array<string>(COUNTS[word]).fill(clause[0])
        else {
            out = inFront ? [...clause, ...out] : [...out, ...clause]
            inFront = word === "after"
        }
    }
    return out
}

export const sample = (clauses: number): string[] => {
    const pick = (list: string[]) => list[Math.floor(Math.random() * list.length)]
    return Array.from({length: clauses}, (_, i) => [
        ...(i ? [pick(["then", "after"])] : []), pick(Object.keys(ACTIONS)), ...[[], ["twice"], ["thrice"]][Math.floor(Math.random() * 3)],
    ]).flat()
}
