const SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹"

const split = (v: number, digits: number): [string, number] => {
    const [mantissa, exponent] = v.toExponential(digits).split("e")
    return [mantissa.replace("-", "−"), Number(exponent)]
}

const raise = (n: number): string => `${n < 0 ? "⁻" : ""}${[...String(Math.abs(n))].map((d) => SUPERSCRIPT[Number(d)]).join("")}`

// 데모의 수를 본문의 표와 같은 모양(1.6·10⁻³)으로 적는다.
export const scientific = (v: number, digits = 1): string => {
    if (!Number.isFinite(v)) return v > 0 ? "∞" : String(v)
    const [mantissa, exponent] = split(v, digits)
    return exponent === 0 ? mantissa : `${mantissa}·10${raise(exponent)}`
}

export const scientificTex = (v: number, digits = 1): string => {
    if (!Number.isFinite(v)) return v > 0 ? "\\infty" : "-\\infty"
    const [mantissa, exponent] = split(v, digits)
    return exponent === 0 ? mantissa.replace("−", "-") : `${mantissa.replace("−", "-")} \\cdot 10^{${exponent}}`
}
