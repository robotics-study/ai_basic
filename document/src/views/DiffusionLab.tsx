import {useState} from "react"
import {useTr} from "../i18n"
import DigitSampleLab from "./DigitSampleLab"
import ParticlesLab from "./ParticlesLab"

const DiffusionLab = () => {
    const t = useTr()
    const [digits, setDigits] = useState(false)
    return (
        <section className="lab">
            <div className="row">
                <button className={digits ? "chip" : "chip on"} onClick={() => setDigits(false)}>{t("points in the plane", "평면 위의 점")}</button>
                <button className={digits ? "chip on" : "chip"} onClick={() => setDigits(true)}>{t("digits", "숫자 이미지")}</button>
            </div>
            {digits ? <DigitSampleLab/> : <ParticlesLab/>}
        </section>
    )
}

export default DiffusionLab
